# Step 1 — Spiegazione Dettagliata: Terreno fBm su GPU & Renderer OpenGL Zero-Copy

Questo documento descrive nel dettaglio tutto ciò che è stato implementato, compilato e verificato nello **Step 1** del progetto **Real-Time Procedural Hydraulic Erosion on GPU (CUDA + OpenGL)**.

---

## 1. Obiettivo dello Step 1
L'obiettivo dello Step 1 è costruire l'intera pipeline grafica e di generazione procedurale del terreno direttamente in VRAM:
1. Generare una heightmap 2D $N \times N$ ($1024 \times 1024$ e $2048 \times 2048$) su GPU tramite rumore **fBm (Fractional Brownian Motion)** multi-ottava.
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
    ├── main.cpp                     # Loop OpenGL 4.5, input camera, pannello Dear ImGui, flag --check
    ├── common/
    │   └── erosion_params.h         # Parametri fBm/erosione, TerrainVertex, PCG hash, pesi brush
    ├── cuda/
    │   ├── cuda_utils.cuh           # Macro CUDA_CHECK / CUDA_CHECK_LAST_ERROR e helper divUp
    │   ├── cuda_kernels.h           # Dichiarazioni host dei kernel fBm e mesh interop
    │   ├── fbm_kernel.cu            # Kernel Perlin 2D multi-ottava + timing cudaEvent_t
    │   └── mesh_interop.cu          # Mapping VBO zero-copy + calcolo normali centrali
    └── gl/
        ├── shader.h / shader.cpp    # Caricamento, compilazione, linking e uniform GLSL
        ├── camera.h / camera.cpp    # Camera 3D Orbit + Free-Fly
        └── terrain_mesh.h / .cpp    # Setup VAO/VBO/EBO uint32_t e registrazione cudaGraphicsResource
```

---

## 3. Dettaglio Tecnico dei Moduli Implementati

### 3.1 Parametri Condivisi e PCG Hash (`src/common/erosion_params.h`)
- **`FbmParams`**: gestisce risoluzione (`gridSize` = `1024` o `2048`), estensione spaziale (`worldSize = 1024.0f`), ampiezza verticale (`amplitude = 160.0f`), frequenza base (`0.0028f`), `lacunarity` (`2.05f`), `gain` (`0.48f`), `ridgeWeight` (`0.30f`), `octaves` (`6`) e `seed` (`1337u`).
- **`SimParams` / `BrushSize` / `computeRadialBrushWeights`**: predisposti per gli Step 2 e 3 (parametri fisici dell'erosione Lagrangiana, `maxSteps = 64`, pesi radiali normalizzati $3 \times 3$ e $5 \times 5$).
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
  - Modella la distribuzione altimetrica (`powf(..., 1.35f) * amplitude`) per ottenere valli più ampie e cime più scolpite.
- Misura il tempo puro di esecuzione via `cudaEvent_t` (escludendo allocazioni).
- **Statistiche compilazione `ptxas`:**
  - `sm_86` (RTX 3070): **26 registri**, `0` byte stack frame, `0` byte spill.
  - `sm_120` (RTX 5060): **28 registri**, `0` byte stack frame, `0` byte spill.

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
  - Pannello live con GPU attiva, FPS e ms/frame, tempi CUDA (`fBm Kernel` e `Interop VBO`), switch istantaneo tra **`1024 x 1024`** e **`2048 x 2048`**, slider per ottave/frequenza/ampiezza/lacunarity/gain/ridge weight, rigenerazione fBm, controlli camera, wireframe, visualizzazione normali, luce solare, nebbia e checkbox **`Continuous CUDA-GL Interop`** per testare le prestazioni anche aggiornando il VBO ogni singolo frame.

---

## 4. Risultati della Verifica Eseguita (`--check`)

Dopo la compilazione in modalità `RelWithDebInfo` (`sm_86` + `sm_120`), l'esecuzione del test automatico `.\build\hydraulic_erosion.exe --check` sulla **NVIDIA GeForce RTX 3070 Laptop GPU** ha prodotto il seguente output:

```text
=== Step 1 Automated Verification ===
Grid 1024x1024 (1048576 vertices, 2093058 tris) | fBm: 0.370 ms | Interop: 1.363 ms | H sample [49.92, 86.76] | GL err: 0x0
Grid 2048x2048 (4194304 vertices, 8380418 tris) | fBm: 0.864 ms | Interop: 0.865 ms | H sample [49.92, 86.77] | GL err: 0x0
Step 1 Verification: PASSED
```

- A $1024 \times 1024$ ($\sim 2.09\text{M}$ triangoli): generazione fBm in **$0.370\text{ ms}$**, aggiornamento VBO + normali in **$1.363\text{ ms}$**.
- A $2048 \times 2048$ ($\sim 8.38\text{M}$ triangoli): generazione fBm in **$0.864\text{ ms}$**, aggiornamento VBO + normali in **$0.865\text{ ms}$**, nessun errore OpenGL (`0x0`).

---

## 5. Comandi per Compilare e Lanciare
- **Compilazione (da PowerShell con ambiente Visual Studio x64 + Ninja):**
  ```powershell
  cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat`" >nul && cmake --build build -j"
  ```
- **Esecuzione finestra interattiva 3D:**
  ```powershell
  .\build\hydraulic_erosion.exe
  ```
  (oppure partendo direttamente a $2048 \times 2048$ con `.\build\hydraulic_erosion.exe --grid 2048`).
- **Test automatico headless su entrambe le risoluzioni:**
  ```powershell
  .\build\hydraulic_erosion.exe --check
  ```
