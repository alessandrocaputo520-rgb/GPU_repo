#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "cuda/cuda_utils.cuh"

// Forza l'uso della GPU NVIDIA dedicata su laptop Windows (Optimus) per garantire
// che il contesto OpenGL e il contesto CUDA condividano la stessa GPU fisica.
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}

int runCudaStep0SmokeTest();

namespace {

void glfwErrorCallback(int error, const char* description) {
    std::fprintf(stderr, "[GLFW ERROR] (%d): %s\n", error, description);
}

struct SystemInfo {
    std::string gpuName;
    int computeMajor = 0;
    int computeMinor = 0;
    size_t totalVramMB = 0;
    int cudaRuntimeVersion = 0;
    int cudaDriverVersion = 0;
    int smokeTestResult = 0;
    std::string glVendor;
    std::string glRenderer;
    std::string glVersion;
    bool glInteropCompatible = false;
};

SystemInfo gatherSystemInfo() {
    SystemInfo info;

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount > 0) {
        int device = 0;
        CUDA_CHECK(cudaSetDevice(device));

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        info.gpuName = prop.name;
        info.computeMajor = prop.major;
        info.computeMinor = prop.minor;
        info.totalVramMB = prop.totalGlobalMem / (1024 * 1024);

        CUDA_CHECK(cudaRuntimeGetVersion(&info.cudaRuntimeVersion));
        CUDA_CHECK(cudaDriverGetVersion(&info.cudaDriverVersion));
        info.smokeTestResult = runCudaStep0SmokeTest();
    }

    const char* vendor = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
    const char* renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const char* version = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    info.glVendor = vendor ? vendor : "N/A";
    info.glRenderer = renderer ? renderer : "N/A";
    info.glVersion = version ? version : "N/A";

    unsigned int glDeviceCount = 0;
    int glDevices[4] = {};
    cudaError_t glErr = cudaGLGetDevices(&glDeviceCount, glDevices, 4, cudaGLDeviceListAll);
    info.glInteropCompatible = (glErr == cudaSuccess && glDeviceCount > 0);

    return info;
}

} // namespace

int main(int argc, char** argv) {
    bool headlessCheck = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check") == 0) {
            headlessCheck = true;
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
    if (headlessCheck) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    }

    GLFWwindow* window = glfwCreateWindow(1280, 720, "Hydraulic Erosion GPU - Step 0 Verify", nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "Impossibile creare la finestra GLFW (OpenGL 4.5).\n");
        glfwTerminate();
        return EXIT_FAILURE;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        std::fprintf(stderr, "Impossibile inizializzare GLAD.\n");
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    const SystemInfo info = gatherSystemInfo();
    std::printf("=== Step 0 Environment Verification ===\n");
    std::printf("CUDA Device      : %s (sm_%d%d, %zu MB VRAM)\n",
                info.gpuName.c_str(), info.computeMajor, info.computeMinor, info.totalVramMB);
    std::printf("CUDA Driver/RT   : %d / %d\n", info.cudaDriverVersion, info.cudaRuntimeVersion);
    std::printf("CUDA Kernel Test : %d (expected 42)\n", info.smokeTestResult);
    std::printf("OpenGL Renderer  : %s (%s)\n", info.glRenderer.c_str(), info.glVersion.c_str());
    std::printf("CUDA-GL Interop  : %s\n", info.glInteropCompatible ? "READY" : "FAILED");

    if (headlessCheck) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return (info.smokeTestResult == 42 && info.glInteropCompatible) ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 450");

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::Begin("Step 0 - System Verification");
        ImGui::Text("GPU CUDA: %s (sm_%d%d)", info.gpuName.c_str(), info.computeMajor, info.computeMinor);
        ImGui::Text("VRAM totale: %zu MB", info.totalVramMB);
        ImGui::Text("CUDA Driver / Runtime: %d / %d", info.cudaDriverVersion, info.cudaRuntimeVersion);
        ImGui::Text("Kernel Smoke Test: %d", info.smokeTestResult);
        ImGui::Separator();
        ImGui::Text("OpenGL Vendor: %s", info.glVendor.c_str());
        ImGui::Text("OpenGL Renderer: %s", info.glRenderer.c_str());
        ImGui::Text("OpenGL Version: %s", info.glVersion.c_str());
        ImGui::Text("CUDA-GL Interop: %s", info.glInteropCompatible ? "READY" : "NOT COMPATIBLE");
        ImGui::Separator();
        ImGui::Text("FPS: %.1f (%.2f ms)", io.Framerate, 1000.0f / (io.Framerate > 0.0f ? io.Framerate : 1.0f));
        ImGui::End();

        ImGui::Render();
        int displayW = 0, displayH = 0;
        glfwGetFramebufferSize(window, &displayW, &displayH);
        glViewport(0, 0, displayW, displayH);
        glClearColor(0.08f, 0.10f, 0.14f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return EXIT_SUCCESS;
}
