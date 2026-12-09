# Implementation Plan: Real-Time Procedural Hydraulic Erosion on GPU (CUDA + OpenGL)

## 1. Ambiente Verificato & Stack Confermato
Configurazione rilevata sulla macchina locale:
- **GPU:** NVIDIA GeForce RTX 3070 Laptop GPU (Architettura Ampere, `sm_86`, Driver `621.14`)
- **CUDA Toolkit:** `13.4` (`nvcc V13.4.92`)
- **CMake:** `4.4.0-rc2`
- **Build & Dipendenze:** `CMake FetchContent` per scaricare automaticamente **GLFW**, **GLAD**, **GLM** e **Dear ImGui** (backend `imgui_impl_glfw` + `imgui_impl_opengl3`), più `find_package(CUDAToolkit REQUIRED)` e `find_package(OpenMP)`.

---

## 2. Panoramica del Progetto
Il progetto implementa un simulatore e framework di benchmark per **erosione idraulica procedurale basata su particelle Lagrangiane** (gocce d'acqua indipendenti simulate in parallelo, *1 thread = 1 droplet*, max 64 step) su heightmap 2D ad alta risoluzione ($1024 \times 1024$ e $2048 \times 2048$) in tempo reale ($\ge 60\text{ FPS}$).

L'architettura mette a confronto 3 livelli implementativi (**Tier**) sullo stesso algoritmo fisico e sullo stesso terreno iniziale generato tramite **fBm (Fractional Brownian Motion)**:
1. **Tier 1 – CPU Baseline** (`erosion_cpu.cpp`): C++ sequenziale + opzione OpenMP, usata come *ground truth* per verificare la conservazione della massa e calcolare l'**RMSE**.
2. **Tier 2 – GPU Naive** (`erosion_naive.cu`): Accesso diretto alla Global Memory lineare (`float*`) con `atomicAdd` per deposizione ed erosione.
3. **Tier 3 – GPU Optimized** (`erosion_optimized.cu`):
   - **2D Texture Memory** (`cudaTextureObject_t` con `cudaFilterModeLinear`, `cudaAddressModeClamp` e offset `+0.5f`).
   - **Stateless PCG Hash** al posto di `cuRAND` per ridurre la *register pressure* e massimizzare l'occupancy sugli SM.
   - **Spatial Batching** a scacchiera (*checkerboard*) per ridurre le collisioni su `atomicAdd`, aggiornando il binding della texture tra un batch e l'altro.
4. **Visualizzazione Zero-Copy CUDA–OpenGL** (`mesh_interop.cu`): Il VBO OpenGL viene registrato e mappato direttamente in VRAM tramite `cudaGraphicsGLRegisterBuffer` per aggiornare quote $Y$ e normali alle differenze finite senza copie CPU $\leftrightarrow$ GPU.

---

## 3. Scelte Progettuali & Accorgimenti Critici

1. **Compatibilità CMake 4.4 + `FetchContent`:**
   - Librerie con `cmake_minimum_required` datato (es. GLAD) possono generare errori su CMake 4.x. Impostiamo `set(CMAKE_POLICY_VERSION_MINIMUM 3.5)` in `CMakeLists.txt` prima di `FetchContent_MakeAvailable`, oltre a definire manualmente un target statico `imgui` dai sorgenti scaricati.
2. **GPU Dedicata su Laptop Windows (NVIDIA Optimus):**
   - Sui portatili Windows con grafica ibrida (es. RTX 3070 / RTX 5060 Laptop GPU), Windows può avviare il contesto OpenGL sulla iGPU integrata causando il fallimento di `cudaGraphicsGLRegisterBuffer`.
   - **Soluzione:** Esportare in `main.cpp` il simbolo:
     ```cpp
     extern "C" { __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001; }
     ```
3. **Coerenza della Texture Cache & Formato Buffer (`cudaTextureObject_t`):**
   - In CUDA `atomicAdd` non può scrivere su `cudaArray_t`, ma solo su memoria lineare/pitched, mentre la texture cache (`L1tex`) **non è coerente** con le scritture in global memory all'interno dello stesso kernel launch.
   - **Soluzione:** Mantenere la heightmap in memoria GPU lineare (`d_heightmap`) per le `atomicAdd`, e usare `cudaArray_t` + `cudaMemcpy2DToArrayAsync` (layout *block-linear* ottimale per la località spaziale 2D della texture cache) oppure `cudaResourceTypePitch2D` per il `cudaTextureObject_t`, aggiornando la texture tra un *spatial batch* e l'altro.
4. **Allineamento Deterministico CPU vs GPU per RMSE:**
   - Per rendere l'**RMSE** statisticamente significativo tra CPU, GPU Naive e GPU Optimized, tutti e tre i tier condividono la **stessa funzione PCG hash deterministica** (`__host__ __device__`) in `erosion_params.h`, parametrizzata da `(droplet_id, seed)`.
   - Ogni goccia nasce esattamente alle stesse coordinate $(x, y)$ su CPU e GPU, isolando le differenze dovute esclusivamente a `atomicAdd`, filtraggio hardware `tex2D` (`+0.5f`) e ordinamento *checkerboard*.
5. **Indici OpenGL a 32 bit per griglie $\ge 256 \times 256$:**
   - Una griglia $1024^2$ ha $\sim 1.05\text{M}$ vertici e $2048^2$ ha $\sim 4.19\text{M}$ vertici. L'EBO usa obbligatoriamente `uint32_t` (`GL_UNSIGNED_INT`), mai `GL_UNSIGNED_SHORT`.

---

## 4. Struttura del Progetto & Divisione Parallela (2 Sviluppatori)

```text
hydraulic-erosion-gpu/
├── CMakeLists.txt
├── shaders/
│   ├── terrain.vert
│   └── terrain.frag
└── src/
    ├── main.cpp                  # Finestra, camera, UI (Dear ImGui), loop render/benchmark
    ├── common/
    │   ├── erosion_params.h      # Parametri simulazione, PCG hash (__host__ __device__), brush weights
    │   └── metrics.h             # cudaEvent_t timer, RMSE, mass conservation, M droplet-steps/sec
    ├── cpu/
    │   ├── fbm_cpu.cpp           # Generatore fBm di riferimento su CPU
    │   └── erosion_cpu.cpp       # Tier 1: erosione Lagrangiana sequenziale & OpenMP
    ├── cuda/
    │   ├── cuda_utils.cuh        # Macro CUDA_CHECK & helper memoria/texture
    │   ├── fbm_kernel.cu         # Inizializzazione terreno fBm su GPU
    │   ├── erosion_naive.cu      # Tier 2: Global memory + float atomicAdd
    │   ├── erosion_optimized.cu  # Tier 3: 2D Texture + PCG + Checkerboard Spatial Batching
    │   └── mesh_interop.cu       # Zero-copy VBO CUDA-OpenGL & normali finite-difference
    └── gl/
        ├── shader.h / .cpp       # Loader & compiler GLSL
        ├── camera.h / .cpp       # Camera 3D orbitale / free-fly
        └── terrain_mesh.h / .cpp # Setup VAO/VBO/EBO & cudaGraphicsResource
```

- **Sviluppatore A (Rendering, Interop & UI):** `CMakeLists.txt`, `src/gl/*`, `shaders/*`, `src/cuda/mesh_interop.cu`, `src/cuda/fbm_kernel.cu`, `src/main.cpp` (Camera + pannello Dear ImGui).
- **Sviluppatore B (Fisica, Kernel di Erosione & Benchmark):** `src/common/*`, `src/cpu/*`, `src/cuda/erosion_naive.cu`, `src/cuda/erosion_optimized.cu`, suite benchmark & validazione RMSE.

---

## 5. Piano di Implementazione Step-by-Step

### Step 0: Scaffolding & CMake (`FetchContent` + CUDA 13.4) — ✅ Completato
- Creare la struttura di directory e `CMakeLists.txt` (C++17 + CUDA, `CMAKE_CUDA_ARCHITECTURES` impostato su `"86;120"` — verificato con `nvcc --list-gpu-arch` su CUDA 13.4 — così lo stesso binario funziona nativamente sia su **RTX 3070 (`sm_86`)** sia su **RTX 5060 (`sm_120`)**).
- Configurare `FetchContent` per:
  - `glfw` (3.4)
  - `glm` (1.0.1)
  - `glad` (OpenGL 4.5 Core)
  - `imgui` (v1.91+, target statico con `imgui_impl_glfw.cpp` e `imgui_impl_opengl3.cpp`)
- **Verifica:** Configurazione `cmake -B build` (con download dipendenze) e compilazione di un eseguibile minimale con finestra GLFW + contesto OpenGL 4.5 + finestra di test Dear ImGui + query CUDA device.

### Step 1: Terreno fBm su GPU & Renderer OpenGL Zero-Copy — ✅ Completato
1. **`src/common/erosion_params.h`**: Definire `SimParams`, `BrushSize` (`3x3`, `5x5`), costanti fisiche (`inertia`, `gravity`, `evapSpeed`, `sedimentCapacityFactor`, `minSlope`, `erodeSpeed`, `depositSpeed`, `maxSteps = 64`), pesi radiali normalizzati per brush $3 \times 3$ e $5 \times 5$, e la funzione `pcg_hash` `__host__ __device__`.
2. **`src/cuda/cuda_utils.cuh` & `src/cuda/fbm_kernel.cu`**: Inizializzazione heightmap $N \times N$ ($1024^2$ e $2048^2$) su GPU con fBm multi-ottava.
3. **`src/gl/shader.*`, `camera.*`, `terrain_mesh.*`**: Mesh planare $N \times N$ con VAO/VBO/EBO (`uint32_t`) e registrazione VBO con `cudaGraphicsGLRegisterBuffer(..., cudaGraphicsMapFlagsWriteDiscard)`.
4. **`src/cuda/mesh_interop.cu`**: Mapping zero-copy del VBO, aggiornamento quote $Y$ dalla heightmap e calcolo normali alle differenze finite centrali coalescenti (`H[x+1,y] - H[x-1,y]`, `H[x,y+1] - H[x,y-1]`).
5. **`shaders/terrain.vert` & `terrain.frag`**: Shading procedurale per altitudine e pendenza (erba, roccia, neve, sedimento) + illuminazione direzionale.
6. **Pannello Dear ImGui iniziale**: FPS, frame time (ms), risoluzione griglia ($1024^2$ / $2048^2$), seed e rigenerazione fBm, wireframe/lighting toggle.
- **Verifica:** Il terreno fBm $1024^2$ e $2048^2$ si renderizza a $\ge 60\text{ FPS}$ con controlli live funzionanti.

### Step 2: Tier 1 (CPU Baseline) & Tier 2 (GPU Naive) + Validazione
1. **`src/cpu/fbm_cpu.cpp` & `src/cpu/erosion_cpu.cpp`**: Pipeline Lagrangiana a 3 fasi (*Spawn & Slope Lookup*, *Advection & Evaporation*, *Erosion & Deposition* con max 64 step e boundary guard `x >= radius && x < N - 1 - radius`). Modalità single-thread e OpenMP (`#pragma omp parallel for`), partendo dalla copia della stessa heightmap iniziale generata su GPU per validazione RMSE esatta.
2. **`src/cuda/erosion_naive.cu`**: Parametri fisici e pesi brush in `__constant__` memory; kernel con accessi diretti in Global Memory + `atomicAdd` per deposizione ai 4 corner ed erosione con brush radiale e boundary guard rigoroso, più conteggio esatto degli step tramite riduzione in `__shared__` memory per blocco.
3. **`src/common/metrics.h` & Controlli Dear ImGui**: Switch live tra Tier 1 (CPU) e Tier 2 (GPU Naive), scelta brush $3 \times 3$ / $5 \times 5$, modalità **Live Erosion** (gocce/frame durante il rendering a $\ge 60\text{ FPS}$) + batch run, calcolo RMSE e verifica conservazione massa.
- **Verifica:** Nessun accesso out-of-bounds (`compute-sanitizer`), RMSE coerente tra CPU e GPU Naive.

### Step 3: Tier 3 (GPU Optimized — Texture Memory, PCG, Spatial Batching)
1. **2D Texture Memory (`cudaTextureObject_t`)**: Binding con `cudaFilterModeLinear` e `cudaAddressModeClamp`; lettura con `tex2D<float>(texObj, x + 0.5f, y + 0.5f)` per altezza e gradienti, scritture via `atomicAdd` sul buffer lineare `d_heightmap`.
2. **Stateless PCG Hash**: Coordinate iniziali generate nei registri da `(dropletIdx, batchIdx, seed)` senza stati `cuRAND` in VRAM; controllo register pressure con `--ptxas-options=-v`.
3. **Checkerboard Spatial Batching**: Suddivisione di 500k–1M gocce in un **numero configurabile di batch / tile size** (es. `1, 4, 8, 16` passate) su tile a scacchiera non adiacenti, aggiornando la texture tra i batch per ridurre la contesa atomica e permettere il grafico *atomic stall cycles vs. batch size*.
- **Verifica:** Confronto RMSE e speedup rispetto a Tier 2 direttamente da Dear ImGui.

### Step 4: Suite di Benchmark & Profiling Nsight Compute
1. **Modalità Benchmark (pulsante Dear ImGui + CLI headless `--benchmark --no-gl`)**:
   - Matrice: Griglie $1024^2$ / $2048^2$, Gocce `500k` / `1M`, Brush $3 \times 3$ / $5 \times 5$, Batch Size variabile (`1..16`), Tier CPU / CPU-OMP / GPU Naive / GPU Optimized.
   - Metriche via `cudaEvent_t`: tempo kernel puro (ms), **Million droplet-steps/sec** esatti, Speedup GPU/CPU, RMSE vs CPU, FPS/frame time durante live erosion, export su `.csv`.
2. **Profiling NVIDIA Nsight Compute (`ncu`)**:
   - Profilazione isolata dei singoli kernel senza overhead OpenGL per analizzare *Active SM Occupancy*, *L1/Tex Cache Hit Rate*, *Atomic Stall Cycles vs. Batch Size* e *Warp Execution Efficiency*.
