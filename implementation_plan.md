# Implementation Plan: CUDA-Accelerated Hydraulic Erosion for Real-Time Procedural Terrain Generation

## 1. Ambiente Verificato & Hardware Target
Configurazione software verificata e piattaforme target:
- **Target GPU Consumer:**
  - **NVIDIA GeForce RTX 3070 Laptop GPU** (Ampere, `sm_86`)
  - **NVIDIA GeForce RTX 5060 Laptop GPU** (Blackwell, `sm_120`, verificata localmente con 8123 MB VRAM)
- **Target GPU HPC:** **GPU HPC-class del Politecnico di Torino** in modalità headless (`-DENABLE_GUI=OFF -DCMAKE_CUDA_ARCHITECTURES=native`, es. `sm_80`/`sm_90`)
- **CUDA Toolkit:** `13.4` (`nvcc V13.4.92`, `CUDA::cudart` + `CUDA::curand` `10404`)
- **CMake:** `4.2+` / `4.4` con build dual-target:
  - **`hydraulic_erosion_bench`**: eseguibile headless puro (C++17 + CUDA + `cuRAND` + OpenMP, zero dipendenze da OpenGL/GLFW/`FetchContent`) per cluster HPC Linux.
  - **`hydraulic_erosion`** (abilitato con `ENABLE_GUI=ON`, default): viewer interattivo OpenGL 4.5 + Dear ImGui con `CMake FetchContent` (**GLFW 3.4**, **GLM 1.0.1**, **GLAD v0.1.36**, **Dear ImGui v1.91.8**), `find_package(CUDAToolkit REQUIRED)`, `find_package(OpenMP)` e `find_package(OpenGL REQUIRED)`.

---

## 2. Panoramica del Progetto
Il progetto implementa un simulatore e framework di benchmark per **erosione idraulica procedurale basata su particelle Lagrangiane** (*1 CUDA thread = 1 droplet*, fino a `maxSteps = 64` step) su heightmap 2D generate su GPU tramite fBm multi-ottava con **4 preset geologici** (`Smooth Hills`, `Alpine Ridges`, `Canyon Basin`, `Volcanic Crater`) alle risoluzioni **$1024 \times 1024$**, **$2048 \times 2048$** e **$4096 \times 4096$** (headless HPC), con scalatura spaziale `worldSize = static_cast<float>(gridSize)` (`cellSize` $\approx 1.0$) e rendering OpenGL in tempo reale ($\ge 60\text{ FPS}$, frame time $< 16.6\text{ ms}$).

La pipeline mette a confronto 3 livelli implementativi (**Tier**) sullo stesso algoritmo fisico a 3 fasi (*Spawn & Slope Lookup*, *Advection & Evaporation*, *Erosion & Deposition* su 4 corner o brush radiale $3 \times 3$ / $5 \times 5$ in `__constant__` memory):
1. **CPU Baseline** (`erosion_cpu.cpp`): implementazione C++ sequenziale + **OpenMP**, usata sia per i tempi di speedup sia come *ground truth* numerica (**heightmap RMSE** e **conservazione totale della massa di sedimento**).
2. **GPU Naive (Global Memory + Atomics)** (`erosion_naive.cu`): mapping diretto *1 thread = 1 droplet* su VRAM lineare (`float*`) con `atomicAdd()` in virgola mobile e stato PRNG **`cuRAND`** (`curand_kernel.h`) di default, per isolare i colli di bottiglia di contesa atomica e register pressure.
3. **GPU Optimized** (`erosion_optimized.cu`):
   - **2D Texture Memory** (`cudaTextureObject_t` con `cudaFilterModeLinear`, `cudaAddressModeClamp` e offset `+0.5f`) per filtraggio bilineare hardware su spatial cache.
   - **Stateless PCG Hash** al posto di `cuRAND` per ridurre la *register pressure* e aumentare l'SM occupancy.
   - **Checkerboard Spatial Batching** configurabile per minimizzare le collisioni atomiche, aggiornando il binding della texture tra un batch e l'altro.
4. **CUDA–OpenGL Interop (Zero-Copy)** (`mesh_interop.cu`): registrazione diretta del VBO (`cudaGraphicsGLRegisterBuffer`) per aggiornare in VRAM quote $Y$ e normali alle differenze finite centrali, renderizzate con slope/altitude shading a $\ge 60\text{ FPS}$.

### Suite di Benchmark Standardizzata (`BM-01` – `BM-06`, in `src/common/erosion_params.h`)
| ID | Preset & Griglia | Workload Gocce | Brush | Fattore di Stress Primario | Modalità |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BM-01** | Smooth Hills (`1024×1024`) | `250k` (64 step) | `3×3` | Baseline validation & bassa contesa | GUI + Headless |
| **BM-02** | Alpine Ridges (`1024×1024`) | `500k` (64 step) | `3×3` | Convergenza ad alto gradiente nelle valli | GUI + Headless |
| **BM-03** | Alpine Ridges (`1024×1024`) | `500k` (64 step) | `5×5` | Forte pressione in scrittura (25 atomics/step) | GUI + Headless |
| **BM-04** | Canyon Basin (`2048×2048`) | `1M` (64 step) | `3×3` | Cache footprint & letture non coalescenti | GUI + Headless |
| **BM-05** | Volcanic Crater (`2048×2048`) | `1M` (64 step) | `5×5` | Carico combinato di picco (massima contesa) | GUI + Headless |
| **BM-06** | HPC Headless Scaling (`4096×4096`) | `2M+` (64 step) | `5×5` | Scaling memoria e atomiche cross-GPU su HPC | Headless HPC |

---

## 3. Scelte Progettuali & Accorgimenti Critici

1. **Modalità Headless Pura per Cluster HPC Politecnico (`ENABLE_GUI=OFF`):**
   - I nodi di calcolo HPC Linux tipicamente non dispongono di server grafico (X11/Wayland), librerie OpenGL/GLFW o accesso internet a runtime di build.
   - **Soluzione:** `CMakeLists.txt` definisce sempre il target `hydraulic_erosion_bench` (senza OpenGL né `FetchContent`) e racchiude `OpenGL`, `FetchContent` e `hydraulic_erosion` dentro `if(ENABLE_GUI)`. Sui nodi HPC si compila con `-DENABLE_GUI=OFF -DCMAKE_CUDA_ARCHITECTURES=native`.
2. **Compatibilità CMake 4.x + `FetchContent` (GUI):**
   - Impostiamo `set(CMAKE_POLICY_VERSION_MINIMUM 3.5)` prima di `project(...)` e `FetchContent_MakeAvailable`, con `GLAD_REPRODUCIBLE ON` e target statico `imgui` dedicato.
3. **GPU Dedicata su Laptop Windows (NVIDIA Optimus) & Portabilità Linux:**
   - Sui laptop Windows con grafica ibrida è necessario forzare la GPU NVIDIA dedicata per evitare il fallimento di `cudaGraphicsGLRegisterBuffer`.
   - **Soluzione:** Esportare `NvOptimusEnablement` in `main.cpp` protetto da `#ifdef _WIN32` così da non rompere la compilazione su Linux:
     ```cpp
     #ifdef _WIN32
     extern "C" { __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001; }
     #endif
     ```
4. **Coerenza della Texture Cache & Formato Buffer (`cudaTextureObject_t`):**
   - `atomicAdd` non può scrivere su `cudaArray_t`, e la texture cache (`L1tex`) non è coerente con le scritture in global memory nello stesso kernel launch.
   - **Soluzione:** Mantenere `d_heightmap` in VRAM lineare per le `atomicAdd` e aggiornare `cudaArray_t` via `cudaMemcpy2DToArrayAsync` (o `cudaResourceTypePitch2D`) per il `cudaTextureObject_t` tra un *spatial batch* e l'altro.
5. **Strategia `cuRAND` vs. Stateless PCG Hash & Validazione RMSE:**
   - **Confronto architetturale (Nsight Compute):** *GPU Naive* usa `curand_kernel.h` di default mentre *GPU Optimized* lo sostituisce con lo stateless PCG hash (`pcg_hash` in `erosion_params.h`), permettendo di misurare direttamente il calo di *register pressure* e l'aumento di SM occupancy.
   - **Validazione numerica (RMSE):** CPU Baseline e *GPU Optimized* condividono lo stesso `pcg_hash` `__host__ __device__` parametrizzato su `(droplet_id, seed)` per avere spawn identici 1-a-1; inoltre `SimParams::useDeterministicPcgInNaive` permette di attivare temporaneamente gli spawn PCG anche in *GPU Naive* per isolare il contributo di `atomicAdd` nell'RMSE contro la CPU.
6. **Scalatura Spaziale (`worldSize = gridSize`) & Indici 32-bit:**
   - `syncWorldSizeToGrid()` imposta `worldSize = static_cast<float>(gridSize)` mantenendo costante la risoluzione fisica per cella (`cellSize` $\approx 1.0$) tra `1024`, `2048` e `4096`.
   - L'EBO di `TerrainMesh` usa `uint32_t` (`GL_UNSIGNED_INT`) su tutte le griglie fino a `4096×4096`.

---

## 4. Struttura del Progetto & Divisione Parallela (2 Sviluppatori)

```text
GPU_repo/
├── CMakeLists.txt                  # ENABLE_GUI, CUDA::curand, target bench + viewer
├── shaders/
│   ├── terrain.vert
│   └── terrain.frag
└── src/
    ├── main.cpp                    # Viewer OpenGL 4.5, camera, UI Dear ImGui, --check/--grid/--benchmark
    ├── bench_main.cpp              # Runner CLI headless puro (BM-01..BM-06, nessun include OpenGL/GLFW)
    ├── common/
    │   ├── erosion_params.h        # TerrainPreset, BenchmarkConfig (BM-01..BM-06), SimParams, PCG hash, brush weights
    │   └── metrics.h               # cudaEvent_t timer, RMSE, mass conservation, M droplet-steps/sec, CSV export
    ├── cpu/
    │   └── erosion_cpu.cpp         # Tier 1: erosione Lagrangiana sequenziale & OpenMP (da copy heightmap GPU)
    ├── cuda/
    │   ├── cuda_utils.cuh          # Macro CUDA_CHECK / CUDA_CHECK_LAST_ERROR & helper divUp/texture
    │   ├── cuda_kernels.h          # Dichiarazioni host dei kernel CUDA (fBm, erosione, interop)
    │   ├── fbm_kernel.cu           # Generatore heightmap fBm su GPU con i 4 preset geologici
    │   ├── erosion_naive.cu        # Tier 2: Global memory + float atomicAdd + cuRAND (opz. PCG)
    │   ├── erosion_optimized.cu    # Tier 3: 2D Texture + PCG + Checkerboard Spatial Batching
    │   └── mesh_interop.cu         # Zero-copy VBO CUDA-OpenGL & normali alle differenze finite centrali
    └── gl/
        ├── shader.h / .cpp         # Loader & compiler GLSL
        ├── camera.h / .cpp         # Camera 3D orbitale / free-fly scalata su worldSize
        └── terrain_mesh.h / .cpp   # Setup VAO/VBO/EBO uint32_t & cudaGraphicsResource
```

- **Sviluppatore A (Rendering, Interop, UI & Build):** `CMakeLists.txt`, `src/gl/*`, `shaders/*`, `src/cuda/mesh_interop.cu`, `src/cuda/fbm_kernel.cu`, `src/main.cpp` (Camera + pannello Dear ImGui).
- **Sviluppatore B (Fisica, Kernel di Erosione, Headless HPC & Benchmark):** `src/common/*`, `src/bench_main.cpp`, `src/cpu/erosion_cpu.cpp`, `src/cuda/erosion_naive.cu`, `src/cuda/erosion_optimized.cu`, suite `BM-01`..`BM-06` & profiling Nsight Compute.

---

## 5. Piano di Implementazione Step-by-Step

### Step 0: Scaffolding, CMake Dual-Target & Verifica Ambiente — ✅ Completato
- Configurato `CMakeLists.txt` (C++17 + CUDA 13.4, `CMAKE_CUDA_ARCHITECTURES="86;120"` sovrascrivibile su HPC con `native`, `--ptxas-options=-v`, `OpenMP`, `CUDA::curand`, opzione `ENABLE_GUI`).
- Creato il target headless puro `hydraulic_erosion_bench` (`src/bench_main.cpp`) e il viewer `hydraulic_erosion` (`src/main.cpp` con `#ifdef _WIN32` su `NvOptimusEnablement` e `FetchContent` per GLFW, GLM, GLAD, Dear ImGui).
- **Verifica:** Build completate sia con `ENABLE_GUI=ON` sia in modalità pura headless `-DENABLE_GUI=OFF` (zero `FetchContent`, zero OpenGL).

### Step 1: Terreno fBm (4 Preset), Benchmark Suite & Renderer OpenGL Zero-Copy — ✅ Completato
1. **`src/common/erosion_params.h`**: Definiti `TerrainPreset` (`SmoothHills`, `AlpineRidges`, `CanyonBasin`, `VolcanicCrater`), `BenchmarkConfig` (`BM-01`..`BM-06`), `FbmParams` con `syncWorldSizeToGrid()`, `SimParams` (con `maxSteps = 64`, `evapRate`, `useDeterministicPcgInNaive`), `BrushSize` (`3x3`, `5x5`), pesi radiali normalizzati e `pcg_hash` `__host__ __device__`.
2. **`src/cuda/cuda_utils.cuh`, `cuda_kernels.h` & `fbm_kernel.cu`**: Generazione heightmap $N \times N$ (`1024`, `2048`, `4096`) su GPU con fBm multi-ottava e shaping dedicato per tutti e 4 i preset geologici (`0` byte di spill su `sm_86` e `sm_120`).
3. **`src/gl/shader.*`, `camera.*`, `terrain_mesh.*`**: Mesh planare con EBO `uint32_t`, registrazione VBO zero-copy (`cudaGraphicsGLRegisterBuffer(..., cudaGraphicsMapFlagsWriteDiscard)`) e camera con `farPlane`/`maxOrbitDistance_`/`moveSpeed` scalati su `worldSize`.
4. **`src/cuda/mesh_interop.cu`**: Mapping zero-copy del VBO, aggiornamento quote $Y$ e normali alle differenze finite centrali coalescenti `((H[x-1,y] - H[x+1,y]) / dx, 1, (H[x,y-1] - H[x,y+1]) / dz)`.
5. **`shaders/terrain.vert` & `terrain.frag`**: Slope & altitude shading (sedimento, erba, roccia, neve, nebbia esponenziale) + illuminazione direzionale.
6. **UI Dear ImGui & CLI (`src/main.cpp`, `src/bench_main.cpp`)**: Controlli live per preset, quick-load `BM-01`..`BM-05`, risoluzione `1024`/`2048` (`4096` da CLI/headless), parametri fBm, wireframe/normali/VSync.
- **Verifica:** Superati sia `hydraulic_erosion_bench --check` (tutti i `BM-01`..`BM-06` fino a `4096×4096` + verifica `cuRAND`/`OpenMP`) sia `hydraulic_erosion --check` (`GL err: 0x0`).

### Step 2: CPU Baseline (Sequenziale & OpenMP) & Tier 2 (GPU Naive) + Validazione
1. **`src/cpu/erosion_cpu.cpp`**: Pipeline Lagrangiana a 3 fasi (*Spawn & Slope Lookup*, *Advection & Evaporation*, *Erosion & Deposition* con `maxSteps = 64`, deposizione bilineare ai 4 corner ed erosione con brush radiale $3 \times 3$ / $5 \times 5$ e boundary guard `x >= radius && x < N - 1 - radius`). Modalità **Sequenziale** e **OpenMP** (`#pragma omp parallel for` per batch/step o atomic reduction), partendo dalla copia della heightmap generata su GPU per evitare duplicazione dei preset e garantire RMSE esatto.
2. **`src/cuda/erosion_naive.cu`**: Parametri `SimParams` e pesi brush in `__constant__` memory; kernel 1-thread-per-droplet con accessi diretti in Global Memory, `atomicAdd()` in virgola mobile, stato PRNG `cuRAND` (`curand_kernel.h`) di default (con opzione `useDeterministicPcgInNaive` per test RMSE 1-a-1 contro CPU), e conteggio esatto degli step eseguiti tramite riduzione in `__shared__` memory per blocco.
3. **`src/common/metrics.h` & Controlli Dear ImGui**: Switch live tra CPU Sequenziale, CPU OpenMP e GPU Naive, selezione brush $3 \times 3$ / $5 \times 5$, modalità **Live Erosion** (gocce/frame durante rendering a $\ge 60\text{ FPS}$) + batch run, calcolo **RMSE** vs CPU e verifica della **conservazione totale della massa di sedimento** (`ΔTerrainMass` vs sedimento eroso/depositato).
- **Verifica:** Zero accessi out-of-bounds con `compute-sanitizer`, conservazione della massa verificata e RMSE coerente tra CPU e GPU Naive (`useDeterministicPcgInNaive = true`).

### Step 3: Tier 3 (GPU Optimized — Texture Memory, Stateless PCG, Spatial Batching)
1. **2D Texture Memory (`cudaTextureObject_t`)**: Binding su `cudaArray_t` con `cudaFilterModeLinear` e `cudaAddressModeClamp`; lettura con `tex2D<float>(texObj, x + 0.5f, y + 0.5f)` per quota e gradiente bilineare hardware, mantenendo le scritture via `atomicAdd` sul buffer lineare `d_heightmap`.
2. **Stateless PCG Hash al posto di `cuRAND`**: Spawn e sequenze per goccia calcolate nei registri tramite `pcg_hash` da `(dropletIdx, batchIdx, seed)` senza stati `cuRAND` in VRAM; verifica riduzione registri e incremento occupancy con `--ptxas-options=-v` rispetto a GPU Naive.
3. **Checkerboard Spatial Batching**: Suddivisione del carico (`250k`, `500k`, `1M`, `2M+` gocce su griglie `1024`, `2048`, `4096`) in un numero configurabile di batch / tile size (`1, 4, 8, 16` passate) su tile a scacchiera non adiacenti, aggiornando la `cudaArray_t` / texture tra un batch e l'altro per abbattere la contesa atomica e studiare *atomic stall cycles vs. batch size*.
- **Verifica:** Confronto diretto in Dear ImGui e headless di speedup, throughput (Million droplet-steps/sec), massa conservata e RMSE vs CPU rispetto a Tier 2 (GPU Naive).

### Step 4: Suite di Benchmark (`BM-01`–`BM-06`), Profiling Nsight Compute & Cross-GPU Scaling
1. **Runner Benchmark Completo (`hydraulic_erosion_bench` + pannello Benchmark in Dear ImGui)**:
   - Esecuzione automatica sull'intera matrice **`BM-01` – `BM-06`** (`Smooth Hills 1024²/250k/3×3`, `Alpine Ridges 1024²/500k/3×3`, `Alpine Ridges 1024²/500k/5×5`, `Canyon Basin 2048²/1M/3×3`, `Volcanic Crater 2048²/1M/5×5`, `HPC Headless Scaling 4096²/2M+/5×5`), variando batch size (`1..16`) sui 4 tier (`CPU Sequential`, `CPU OpenMP`, `GPU Naive`, `GPU Optimized`).
   - **Metriche High-Level & Export CSV (`metrics.h`)**: latenza kernel pura (ms via `cudaEvent_t`), throughput normalizzato (**Million droplet-steps/sec**), **GPU-vs-CPU speedup** (rispetto a CPU sequenziale e OpenMP), **scaling del costo computazionale per droplet-step**, **heightmap RMSE** e **conservazione totale della massa di sedimento**, oltre a FPS e frame time (`< 16.6 ms`, $\ge 60\text{ FPS}$) durante la live erosion in OpenGL.
2. **Profiling NVIDIA Nsight Compute (`ncu`)**:
   - Profilazione isolata su `hydraulic_erosion_bench` (senza overhead grafico OpenGL) per ricavare:
     - **Roofline model analysis** (*arithmetic intensity* in `FLOP/byte` rispetto ai ceiling di memoria e compute);
     - **Achieved SM occupancy** e impatto della sostituzione `cuRAND` $\rightarrow$ PCG;
     - **Branch / warp execution efficiency** (divergenza nei percorsi delle gocce);
     - **DRAM / L1 / Texture memory throughput** e **cache hit rates** (Global vs. 2D Texture);
     - **Atomic stall cycles** al variare di `batch size` e dimensione brush (`3×3` vs `5×5`).
3. **Analisi Comparativa Cross-GPU:**
   - Confronto sistematico della suite `BM-01`–`BM-06` tra **NVIDIA RTX 3070 Laptop** (`sm_86`), **NVIDIA RTX 5060 Laptop** (`sm_120`) e **GPU HPC-class del Politecnico di Torino** (in modalità headless), analizzando lo scaling del throughput atomico e delle cache insieme alle prestazioni sostenute di rendering OpenGL.
