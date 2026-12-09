cmake_minimum_required(VERSION 3.25)

# Compatibilità con CMake 4.x per dipendenze FetchContent con cmake_minimum_required < 3.5 (es. GLAD)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

# Usa informazioni di debug embedded (/Z7) invece di /Zi + mspdbsrv.exe (evita errori C1902 con MSVC/Ninja)
set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")

# Target multi-architettura di default:
# - 86  : NVIDIA Ampere (RTX 3070 Laptop GPU)
# - 120 : NVIDIA Blackwell (RTX 5060 / 5060 Laptop GPU)
# Su nodi HPC Politecnico usare -DCMAKE_CUDA_ARCHITECTURES=native (es. 80/90)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86;120" CACHE STRING "CUDA architectures (86=RTX 3070, 120=RTX 5060)")
endif()

option(ENABLE_GUI "Build interactive OpenGL/GLFW/ImGui viewer (OFF for headless HPC clusters)" ON)

project(HydraulicErosionGPU VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# Visualizza utilizzo registri/shared memory durante la compilazione CUDA (utile per Step 3 e Nsight Compute)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=-v")

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP)

# ------------------------------------------------------------------------------
# Eseguibile Headless HPC / Benchmark (nessuna dipendenza da OpenGL/GLFW/FetchContent)
# ------------------------------------------------------------------------------
add_executable(hydraulic_erosion_bench
    src/bench_main.cpp
    src/cpu/erosion_cpu.cpp
    src/cuda/fbm_kernel.cu
    src/cuda/erosion_naive.cu
)

target_include_directories(hydraulic_erosion_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(hydraulic_erosion_bench PRIVATE
    CUDA::cudart
    CUDA::curand
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(hydraulic_erosion_bench PRIVATE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    target_compile_options(hydraulic_erosion_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8 /W4>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
    target_compile_definitions(hydraulic_erosion_bench PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(hydraulic_erosion_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    )
endif()

# ------------------------------------------------------------------------------
# Viewer Interattivo OpenGL + Dear ImGui (opzionale, disabilitare su HPC con -DENABLE_GUI=OFF)
# ------------------------------------------------------------------------------
if(ENABLE_GUI)
    find_package(OpenGL REQUIRED)

    include(FetchContent)

    # 1. GLFW 3.4
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG        3.4
        GIT_SHALLOW    TRUE
    )

    # 2. GLM 1.0.1
    set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        glm
        GIT_REPOSITORY https://github.com/g-truc/glm.git
        GIT_TAG        1.0.1
        GIT_SHALLOW    TRUE
    )

    # 3. GLAD (OpenGL 4.5 Core)
    set(GLAD_PROFILE "core" CACHE STRING "" FORCE)
    set(GLAD_API "gl=4.5" CACHE STRING "" FORCE)
    set(GLAD_GENERATOR "c" CACHE STRING "" FORCE)
    set(GLAD_NO_LOADER OFF CACHE BOOL "" FORCE)
    set(GLAD_REPRODUCIBLE ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        glad
        GIT_REPOSITORY https://github.com/Dav1dde/glad.git
        GIT_TAG        v0.1.36
        GIT_SHALLOW    TRUE
    )

    # 4. Dear ImGui (v1.91.8)
    FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.91.8
        GIT_SHALLOW    TRUE
    )

    FetchContent_MakeAvailable(glfw glm glad imgui)

    # Dear ImGui non fornisce un CMakeLists.txt nativo: creiamo una libreria statica dedicata
    add_library(imgui STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_demo.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
    )
    target_include_directories(imgui PUBLIC
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends
    )
    target_link_libraries(imgui PUBLIC glfw OpenGL::GL)
    target_compile_definitions(imgui PUBLIC IMGUI_IMPL_OPENGL_LOADER_GLAD)

    add_executable(hydraulic_erosion
        src/main.cpp
        src/cpu/erosion_cpu.cpp
        src/gl/shader.cpp
        src/gl/camera.cpp
        src/gl/terrain_mesh.cpp
        src/cuda/fbm_kernel.cu
        src/cuda/erosion_naive.cu
        src/cuda/mesh_interop.cu
    )

    target_include_directories(hydraulic_erosion PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_link_libraries(hydraulic_erosion PRIVATE
        glfw
        glm::glm
        glad
        imgui
        OpenGL::GL
        CUDA::cudart
        CUDA::curand
    )

    if(OpenMP_CXX_FOUND)
        target_link_libraries(hydraulic_erosion PRIVATE OpenMP::OpenMP_CXX)
    endif()

    if(MSVC)
        target_compile_options(hydraulic_erosion PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8 /W4>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        )
        target_compile_definitions(hydraulic_erosion PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(hydraulic_erosion PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
        )
    endif()

    # Copia la cartella shaders accanto all'eseguibile dopo il build
    add_custom_command(TARGET hydraulic_erosion POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/shaders
            $<TARGET_FILE_DIR:hydraulic_erosion>/shaders
    )
endif()
