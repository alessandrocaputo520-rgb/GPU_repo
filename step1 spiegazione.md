# Step 1 — Spiegazione Dettagliata: Terreno fBm su GPU & Renderer OpenGL Zero-Copy

Questo documento descrive nel dettaglio tutto ciò che è stato implementato, compilato e verificato nello **Step 1** del progetto **Real-Time Procedural Hydraulic Erosion on GPU (CUDA + OpenGL)**.

---

## 1. Obiettivo dello Step 1
L'obiettivo dello Step 1 è costruire l'intera pipeline grafica e di generazione procedurale del terreno direttamente in VRAM:
1. Generare una heightmap 2D $N \times N$ ($1024 \times 1024$, $2048 \times 2048$ e $4096 \times 4096$ in modalità headless HPC) su GPU tramite rumore **fBm (Fractional Brownian Motion)** multi-ottava e **4 preset geologici** (`Smooth Hills`, `Alpine Ridges`, `Canyon Basin`, `Volcanic Crater`), con scalatura spaziale `worldSize = gridSize` (dimensione cella costante $\approx 1.0$).
2. Costruire la mesh 3D OpenGL (`VAO`/`VBO`/`EBO`) registrando il `VBO` come risorsa CUDA (**Zero-Copy Interop**).
3. Aggiornare in VRAM le quote $Y$ e calcolare le **normali alle differenze finite centrali** con un kernel CUDA coalescente, senza alcuna copia CPU $\leftrightarrow$ GPU per frame.
4. Renderizzare la montagna procedurale in tempo reale ($\ge 60\text{ FPS}$) con shader GLSL (biomi per altitudine/pendenza + illuminazione direzionale) e controlli live tramite **Dear ImGui**.

---

## 2. File Creati e Modificati nello Step 1

```text
GPU_Polito/
├── CMakeLists.txt                   # Aggiornato con tutti i sorgenti C++ e CUDA dello Step 1
├── shaders/
│   ├── terrain.vert                 # Vertex shader (MVP + posizione mondo + normale + quota)
│   └── terrain.frag                 # Fragment shader procedurale (sedimento, erba, roccia, neve, nebbia)
└── src/
    ├── main.cpp                     # Loop OpenGL 4.5, preset/benchmark UI, input camera, flag --check/--grid/--benchmark
    ├── bench_main.cpp               # Eseguibile headless HPC puro (BM-01..BM-06, verifica cuRAND + OpenMP)
    ├── common/
    │   └── erosion_params.h         # TerrainPreset, BenchmarkConfig (BM-01..BM-06), FbmParams, SimParams, PCG hash
    ├── cuda/
    │   ├── cuda_utils.cuh           # Macro CUDA_CHECK / CUDA_CHECK_LAST_ERROR e helper divUp
    │   ├── cuda_kernels.h           # Dichiarazioni host dei kernel fBm e mesh interop
    │   ├── fbm_kernel.cu            # Kernel Perlin 2D multi-ottava + 4 preset + timing cudaEvent_t
    │   └── mesh_interop.cu          # Mapping VBO zero-copy + calcolo normali centrali
    └── gl/
        ├── shader.h / shader.cpp    # Caricamento, compilazione, linking e uniform GLSL
        ├── camera.h / camera.cpp    # Camera 3D Orbit + Free-Fly
        └── terrain_mesh.h / .cpp    # Setup VAO/VBO/EBO uint32_t e registrazione cudaGraphicsResource
```

---

## 3. Dettaglio Tecnico dei Moduli Implementati

### 3.1 Parametri Condivisi, Benchmark Suite e PCG Hash (`src/common/erosion_params.h`)
- **`TerrainPreset` & `FbmParams`**: supporta i 4 preset della proposta (**`SmoothHills`**, **`AlpineRidges`**, **`CanyonBasin`**, **`VolcanicCrater`**) e le risoluzioni **`1024`**, **`2048`**, **`4096`**. La funzione `syncWorldSizeToGrid` mantiene `worldSize = static_cast<float>(gridSize)` così che la scala spaziale per cella resti costante (`cellSize` $\approx 1.0$) al crescere della griglia.
- **Suite Standardizzata `BM-01`–`BM-06` (`getBenchmarkSuite`)**:
  - `BM-01`: Smooth Hills (`1024×1024`, 250k gocce, 64 step, brush `3×3`)
  - `BM-02`: Alpine Ridges (`1024×1024`, 500k gocce, 64 step, brush `3×3`)
  - `BM-03`: Alpine Ridges (`1024×1024`, 500k gocce, 64 step, brush `5×5`)
  - `BM-04`: Canyon Basin (`2048×2048`, 1M gocce, 64 step, brush `3×3`)
  - `BM-05`: Volcanic Crater (`2048×2048`, 1M gocce, 64 step, brush `5×5`)
  - `BM-06`: HPC Headless Scaling — Volcanic Crater (`4096×4096`, 2M gocce, 64 step, brush `5×5`, `headlessOnly = true`)
- **`SimParams` / `BrushSize` / `computeRadialBrushWeights`**: predisposti per gli Step 2 e 3 (`maxSteps = 64`, pesi radiali normalizzati $3 \times 3$ e $5 \times 5$, flag `useDeterministicPcgInNaive` per mantenere `cuRAND` di default su *GPU Naive* e consentire comunque il test RMSE 1-a-1 contro la CPU).
- **`TerrainVertex`** (24 byte/vertice):
  ```cpp
  struct TerrainVertex {
      float px, py, pz;
      float nx, ny, nz;
  };
  ```
- **Stateless PCG Hash (`pcg_hash`, `uint_to_float01`, `pcg_rand01`)**: marcati `__host__ __device__` così la stessa identica sequenza pseudo-casuale sarà condivisa tra CPU e GPU negli step successivi.

---

### 3.2 Generazione Terreno fBm su GPU (`src/cuda/fbm_kernel.cu`)
- Implementa **2D Perlin Gradient Noise** completamente *stateless* nei registri:
  - Interpolazione quintica (`fadeQuintic(t) = 6t^5 - 15t^4 + 10t^3`) per garantire continuità $C^2$ delle derivate (assenza di bande squadrate nelle normali).
  - 8 direzioni gradienti selezionate tramite `pcg_hash` sulle coordinate intere della cella e sul `seed`.
- **`fbmTerrainKernel`**:
  - Esegue `octaves` iterazioni combinando **fBm classico** (`0.5 * n + 0.5`) e **ridged multifractal** (`(1 - |n|)^2`) secondo `ridgeWeight`.
  - Applica una rotazione di dominio tra le ottave ($\cos = 0.8, \sin = 0.6$) per eliminare allineamenti visivi lungo gli assi della griglia.
  - Applica la modellazione geologica specifica del preset (`SmoothHills`, `AlpineRidges`, `CanyonBasin` con meandro e pareti terrazzate, `VolcanicCrater` con cono vulcanico e caldera centrale).
- Misura il tempo puro di esecuzione via `cudaEvent_t` (escludendo allocazioni).
- **Statistiche compilazione `ptxas`:**
  - `sm_86` (RTX 3070): **28 registri**, `32` byte stack frame, `0` byte spill.
  - `sm_120` (RTX 5060): **31 registri**, `32` byte stack frame, `0` byte spill.

---

### 3.3 Zero-Copy CUDA–OpenGL Interop (`src/gl/terrain_mesh.*` & `src/cuda/mesh_interop.cu`)
1. **Setup OpenGL (`TerrainMesh`)**:
   - Alloca il `VBO` direttamente in VRAM (`glBufferData(..., nullptr, GL_DYNAMIC_DRAW)`), senza creare un array di vertici in RAM host.
   - Per una griglia $2048 \times 2048$ ($4\,194\,304$ vertici, $8\,380\,418$ triangoli), il `VBO` occupa $\sim 100.7\text{ MB}$ e l'`EBO` a 32 bit (`uint32_t`, `GL_UNSIGNED_INT`) occupa $\sim 100.6\text{ MB}$.
   - Gli indici seguono un **winding antiorario (CCW)** coerente con la normale verso `+Y`, compatibile con `GL_CULL_FACE`.
   - Registra il VBO su CUDA con `cudaGraphicsGLRegisterBuffer(&cudaVboResource_, vbo_, cudaGraphicsMapFlagsWriteDiscard)` e lo deregistra sempre prima di `glDeleteBuffers` in `destroy()`.
2. **Kernel CUDA (`updateTerrainMeshKernel`)**:
   - Mappa il VBO con `cudaGraphicsMapResources` / `cudaGraphicsResourceGetMappedPointer`.
   - Griglia 2D con blocchi **`32 x 8`**: il warp da 32 thread lungo `X` garantisce **accessi coalescenti** sia in lettura su `d_heightmap[y * gridSize + x]` sia in scrittura su `vertices[idx]`.
   - Calcola le **normali alle differenze finite centrali** con clamping ai bordi della mappa:
     $$n_x = \frac{H[x-1, y] - H[x+1, y]}{\Delta x}, \quad n_y = 1, \quad n_z = \frac{H[x, y-1] - H[x, y+1]}{\Delta z}$$
     normalizzate tramite `rsqrtf(...)`.
   - **Statistiche compilazione `ptxas`:**
     - `sm_86` (RTX 3070): **25 registri**, `0` byte stack frame, `0` byte spill.
     - `sm_120` (RTX 5060): **23 registri**, `0` byte stack frame, `0` byte spill.

---

### 3.4 Shader GLSL, Camera 3D e Interfaccia Dear ImGui
- **Shader (`shaders/terrain.vert`, `shaders/terrain.frag`)**:
  - Calcolano pendenza $\text{slope} = 1 - \max(N_y, 0)$ e quota normalizzata `hNorm`.
  - Miscelano proceduralmente **sedimento** (fondovalle), **erba alpina** (quote medio-basse poco pendenti), **roccia/pareti scoscese** (pendii ripidi) e **neve** (alte quote su pendenze moderate).
  - Applicano luce direzionale solare, luce emisferica cielo/terreno, riflesso speculare su neve/roccia, nebbia atmosferica esponenziale, tone mapping Reinhard e gamma correction (`1/2.2`), oltre alla modalità debug `uShowNormals`.
- **Camera (`src/gl/camera.*`)**:
  - **Orbit**: drag sinistro per ruotare intorno al target, drag destro/centrale per pan, rotellina per zoom, `WASD`/`Q`/`E` per spostare il target.
  - **Free-Fly**: `WASD` + `Q`/`E` (o `Space`/`Shift`) + drag del mouse per esplorare liberamente la mappa.
- **UI Dear ImGui (`src/main.cpp`)**:
  - Pannello live con GPU attiva, FPS e ms/frame, tempi CUDA (`fBm Kernel` e `Interop VBO`), estensione world (`worldSize`) e dimensione cella.
  - Selettore **Preset Terreno** (`Smooth Hills`, `Alpine Ridges`, `Canyon Basin`, `Volcanic Crater`) e **Benchmark Quick-Load** (`BM-01`..`BM-05`), più supporto CLI `--grid 4096` / `--benchmark <ID>` e switch tra `1024×1024` e `2048×2048` (mantenendo `4096×4096` se avviato da CLI).
  - Slider per ottave/frequenza/ampiezza/lacunarity/gain/ridge weight, rigenerazione fBm, controlli camera (con `farPlane`, `moveSpeed` e `maxOrbitDistance` scalati automaticamente su `worldSize`), wireframe, visualizzazione normali, luce solare, nebbia e checkbox **`Continuous CUDA-GL Interop`**.

---

## 4. Risultati delle Verifiche Eseguite (`--check`)

Dopo la compilazione in modalità `RelWithDebInfo` (`sm_86` + `sm_120`) su **NVIDIA GeForce RTX 5060 Laptop GPU** (`sm_120`), entrambi gli eseguibili hanno superato la verifica automatica:

### 4.1 Runner Headless HPC (`.\build\hydraulic_erosion_bench.exe --check`)
```text
=== Headless HPC Environment ===
CUDA Device   : NVIDIA GeForce RTX 5060 Laptop GPU (sm_120, 8123 MB VRAM)
CUDA Drv / RT : 13040 / 13040
cuRAND Version: 10404
OpenMP Threads: 16

=== Headless Step 1 Verification (BM-01 .. BM-06) ===
[BM-01] Smooth Hills     | 1024x1024 (world=1024) | droplets= 250000 (64 steps, 3x3) | fBm=0.280 ms | H[min=29.18, max=63.78, mean=48.14] | finite=yes
[BM-02] Alpine Ridges    | 1024x1024 (world=1024) | droplets= 500000 (64 steps, 3x3) | fBm=0.312 ms | H[min=55.02, max=165.66, mean=109.52] | finite=yes
[BM-03] Alpine Ridges    | 1024x1024 (world=1024) | droplets= 500000 (64 steps, 5x5) | fBm=0.282 ms | H[min=55.02, max=165.66, mean=109.52] | finite=yes
[BM-04] Canyon Basin     | 2048x2048 (world=2048) | droplets=1000000 (64 steps, 3x3) | fBm=0.757 ms | H[min=25.05, max=200.00, mean=145.69] | finite=yes
[BM-05] Volcanic Crater  | 2048x2048 (world=2048) | droplets=1000000 (64 steps, 5x5) | fBm=0.697 ms | H[min=18.27, max=215.40, mean=89.16] | finite=yes
[BM-06] Volcanic Crater  | 4096x4096 (world=4096) | droplets=2000000 (64 steps, 5x5) | fBm=2.298 ms | H[min=21.94, max=266.26, mean=109.85] | finite=yes
Headless Step 1 Verification: PASSED
```

### 4.2 Viewer OpenGL + Interop (`.\build\hydraulic_erosion.exe --check`)
```text
=== Step 1 Automated Verification (All 4 Presets + Interop) ===
[BM-01] Smooth Hills    | 1024x1024 (world=1024, 1048576 verts, 2093058 tris) | fBm: 0.323 ms | Interop: 0.478 ms | H [29.18, 63.78] | GL err: 0x0
[BM-02] Alpine Ridges   | 1024x1024 (world=1024, 1048576 verts, 2093058 tris) | fBm: 0.297 ms | Interop: 0.135 ms | H [55.02, 165.66] | GL err: 0x0
[BM-04] Canyon Basin    | 2048x2048 (world=2048, 4194304 verts, 8380418 tris) | fBm: 0.831 ms | Interop: 0.825 ms | H [25.05, 200.00] | GL err: 0x0
[BM-05] Volcanic Crater | 2048x2048 (world=2048, 4194304 verts, 8380418 tris) | fBm: 0.646 ms | Interop: 0.525 ms | H [18.27, 215.40] | GL err: 0x0
Step 1 Verification: PASSED
```

---

## 5. Comandi per Compilare e Lanciare
- **Compilazione completa (Windows + Ninja + Community VS):**
  ```powershell
  cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" >nul && cmake --build build -j"
  ```
- **Compilazione Headless HPC (Linux / Politecnico, senza OpenGL né FetchContent):**
  ```bash
  cmake -B build_hpc -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_GUI=OFF -DCMAKE_CUDA_ARCHITECTURES=native
  cmake --build build_hpc -j
  ./build_hpc/hydraulic_erosion_bench --check
  ```
- **Esecuzione finestra interattiva 3D:**
  ```powershell
  .\build\hydraulic_erosion.exe
  ```
  (oppure partendo da un benchmark/risoluzione specifica, es. `.\build\hydraulic_erosion.exe --benchmark BM-05` o `--grid 4096`).
- **Test automatici headless:**
  ```powershell
  .\build\hydraulic_erosion_bench.exe --list
  .\build\hydraulic_erosion_bench.exe --check
  .\build\hydraulic_erosion.exe --check
  ```
