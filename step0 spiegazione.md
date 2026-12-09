# Step 0 — Spiegazione Dettagliata: Scaffolding, CMake e Verifica Ambiente

Questo documento descrive nel dettaglio tutto ciò che è stato realizzato, configurato e verificato nello **Step 0** del progetto **Real-Time Procedural Hydraulic Erosion on GPU (CUDA + OpenGL)**.

---

## 1. Obiettivo dello Step 0
Prima di implementare il terreno procedurale, gli shader o i kernel di erosione, lo Step 0 ha lo scopo di garantire che:
1. La struttura modulare del progetto sia pronta per ospitare i componenti C++, OpenGL e CUDA.
2. Il build system (`CMake`) scarichi e compili correttamente tutte le dipendenze (`GLFW`, `GLM`, `GLAD`, `Dear ImGui`) insieme a `CUDA Toolkit` e `OpenMP`.
3. Il compilatore CUDA (`nvcc`) generi codice nativo sia per **NVIDIA RTX 3070 (`sm_86`)** sia per **NVIDIA RTX 5060 (`sm_120`)**.
4. Il contesto **OpenGL 4.5** giri sulla **GPU NVIDIA dedicata** (non sulla iGPU integrata) e l'interoperabilità **CUDA–OpenGL** risulti pronta (`READY`).

---

## 2. Struttura delle Cartelle e File Creati

```text
GPU_Polito/
├── .gitignore
├── CMakeLists.txt
├── shaders/                     # Predisposta per terrain.vert / terrain.frag (Step 1)
├── src/
│   ├── main.cpp                 # Finestra GLFW, GLAD, Dear ImGui e verifica CUDA-GL (Windows Optimus guardato #ifdef _WIN32)
│   ├── bench_main.cpp           # Runner headless puro (zero OpenGL/GLFW, adatto a cluster HPC Linux)
│   ├── common/                  # erosion_params.h (preset terreno, benchmark suite BM-01..BM-06, PCG, pesi brush)
│   ├── cpu/                     # Predisposta per fbm_cpu.cpp ed erosion_cpu.cpp
│   ├── gl/                      # shader, camera e terrain_mesh
│   └── cuda/
│       ├── cuda_utils.cuh       # Macro CUDA_CHECK e CUDA_CHECK_LAST_ERROR
│       ├── cuda_kernels.h       # Dichiarazioni host dei kernel CUDA
│       ├── fbm_kernel.cu        # Kernel fBm procedurale con i 4 preset geologici
│       └── mesh_interop.cu      # Mapping VBO zero-copy e normali centrali
└── build/                       # Generata da CMake (ignorata da git)
```

---

## 3. Analisi di `CMakeLists.txt` (Scelte e Accorgimenti Tecnici)

### 3.1 Compatibilità Multi-GPU (`RTX 3070` + `RTX 5060` + HPC Politecnico)
```cmake
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86;120" CACHE STRING "CUDA architectures (86=RTX 3070, 120=RTX 5060)")
endif()
option(ENABLE_GUI "Build interactive OpenGL/GLFW/ImGui viewer (OFF for headless HPC clusters)" ON)
```
- Con `nvcc --list-gpu-arch` su **CUDA 13.4** (`V13.4.92`) è stato verificato il supporto nativo sia a `compute_86` (Ampere, RTX 3070 / 3070 Laptop) sia a `compute_120` (Blackwell, RTX 5060 / 5060 Laptop).
- Compilando con `"86;120"`, `nvcc` genera codice macchina SASS per entrambe le architetture nello stesso eseguibile.
- Sui nodi **HPC Politecnico** (Linux headless senza display/X11 né accesso internet ai repo esterni), si può compilare il solo eseguibile `hydraulic_erosion_bench` disattivando `FetchContent` e OpenGL con:
  ```bash
  cmake -B build_hpc -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_GUI=OFF -DCMAKE_CUDA_ARCHITECTURES=native
  cmake --build build_hpc -j
  ```

### 3.2 Compatibilità CMake 4.4 (`CMAKE_POLICY_VERSION_MINIMUM 3.5`)
- Su **CMake 4.4.0-rc2**, librerie esterne con `cmake_minimum_required` inferiore a `3.5` (come `glm 1.0.1` e `glad v0.1.36`) genererebbero un errore bloccante di policy.
- Impostando `set(CMAKE_POLICY_VERSION_MINIMUM 3.5)` prima di `project(...)` e `FetchContent_MakeAvailable(...)`, tutte le dipendenze configurano senza errori.

### 3.3 Fix per MSVC + Ninja (`CMAKE_MSVC_DEBUG_INFORMATION_FORMAT`)
- Durante i test iniziali su Windows con Visual Studio 18 / MSVC `19.51`, la modalità di debug predefinita (`/Zi /FS`) richiede il processo condiviso `mspdbsrv.exe`, che generava `fatal error C1902`.
- Impostando:
  ```cmake
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
  ```
  MSVC usa il flag `/Z7` (informazioni di debug incorporate direttamente nei file `.obj`), eliminando del tutto `mspdbsrv.exe`.

### 3.4 Diagnostica Registri CUDA (`--ptxas-options=-v`)
- `set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=-v")` istruisce `nvcc` a stampare per ogni kernel compilato:
  - numero di registri usati per thread,
  - eventuali *spill* in local memory,
  - byte di constant/shared memory.
- Questo dato sarà fondamentale nello Step 3 (ottimizzazione register pressure con PCG hash) e per l'analisi con **NVIDIA Nsight Compute**.

### 3.5 Gestione Dipendenze con `FetchContent`
Le quattro librerie grafiche/matematiche sono scaricate automaticamente in `build/_deps/`:

| Libreria | Versione / Tag | Scopo | Note di configurazione |
| :--- | :--- | :--- | :--- |
| **GLFW** | `3.4` | Finestra, contesto OpenGL, input mouse/tastiera | Disabilitati `DOCS`, `TESTS`, `EXAMPLES`, `INSTALL` |
| **GLM** | `1.0.1` | Vettori, matrici 3D, trasformazioni camera | `GLM_BUILD_TESTS OFF` |
| **GLAD** | `v0.1.36` | Loader funzioni **OpenGL 4.5 Core** | `GLAD_REPRODUCIBLE ON` per usare il file `gl.xml` locale senza download a build-time |
| **Dear ImGui** | `v1.91.8` | Interfaccia grafica live (parametri, tier, benchmark) | Non ha `CMakeLists.txt` nativo: creato target statico `imgui` con backend `glfw` + `opengl3` e macro `IMGUI_IMPL_OPENGL_LOADER_GLAD` |

> **Nota su `GLAD_REPRODUCIBLE ON`:** senza questa opzione, durante la compilazione GLAD esegue uno script Python che scarica `gl.xml` da GitHub. Abilitandola, usa la copia inclusa nel repository rendendo possibili le build successive completamente offline.

### 3.6 Librerie di Sistema, Target Headless e Post-Build
- Collegamento a `CUDA::cudart`, `CUDA::curand` (per il confronto *GPU Naive cuRAND* vs *GPU Optimized stateless PCG*) e `OpenMP::OpenMP_CXX` su entrambi i target; `OpenGL::GL`, `glfw`, `glm::glm`, `glad`, `imgui` sono collegati solo a `hydraulic_erosion` quando `ENABLE_GUI=ON`.
- Target **`hydraulic_erosion_bench`** (`src/bench_main.cpp`): sempre compilato, zero dipendenze grafiche.
- Regola `POST_BUILD` che copia automaticamente la cartella `shaders/` nella directory dell'eseguibile (`build/shaders/`) quando `ENABLE_GUI=ON`.

---

## 4. Analisi dei File Sorgente Creati

### 4.1 `.gitignore`
Ignora la directory `build/`, artefatti di Visual Studio/IDE (`.vs/`, `.vscode/`), file temporanei di profiling (`*.ncu-rep`, `*.nsys-rep`) e output tabellari (`*.csv`).

### 4.2 `src/cuda/cuda_utils.cuh`
Definisce due macro riutilizzabili in tutti i moduli `.cu`:
- `CUDA_CHECK(call)`: avvolge chiamate sincronizzate alla CUDA Runtime API (`cudaMalloc`, `cudaMemcpy`, `cudaDeviceSynchronize`, ecc.) stampando file, riga, descrizione testuale e codice errore in caso di fallimento.
- `CUDA_CHECK_LAST_ERROR()`: intercetta errori asincroni di configurazione/lancio subito dopo l'esecuzione di un kernel `<<<grid, block>>>(...)`.

### 4.3 `src/cuda/fbm_kernel.cu` (Stub Temporaneo Step 0)
Contiene un piccolo kernel di test (`step0PingKernel`) e la funzione host `runCudaStep0SmokeTest()` che:
1. alloca un `int` in VRAM,
2. lancia il kernel compilato per `sm_86` e `sm_120`,
3. sincronizza la GPU e copia il valore `42` in RAM host.

Nello **Step 1** questo stub verrà sostituito con il generatore procedurale fBm per le heightmap $1024^2$ e $2048^2$.

### 4.4 `src/main.cpp`
Esegue la verifica completa dell'ambiente GPU + Grafica:
1. **Force NVIDIA GPU (Optimus, solo Windows):**
   ```cpp
   #ifdef _WIN32
   extern "C" {
   __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
   }
   #endif
   ```
   Sui portatili Windows con grafica ibrida, forza il driver a eseguire OpenGL sulla GPU dedicata NVIDIA invece che sulla iGPU integrata; è protetto con `#ifdef _WIN32` per garantire la compilazione anche su Linux.
2. **Inizializzazione OpenGL 4.5 Core + GLAD + GLFW:** crea una finestra `1280x720` (o invisibile se avviato con `--check`).
3. **Raccolta info di sistema (`gatherSystemInfo`):**
   - legge nome GPU, Compute Capability, VRAM totale, versione Driver/Runtime CUDA;
   - esegue `runCudaStep0SmokeTest()`;
   - legge `GL_VENDOR`, `GL_RENDERER`, `GL_VERSION`;
   - verifica tramite `cudaGLGetDevices(...)` che il contesto OpenGL attivo sia interoperabile con CUDA.
4. **Doppia modalità di esecuzione:**
   - `--check`: stampa il report su console ed esce subito con codice `0` se smoke-test e CUDA-GL interop hanno avuto successo (utile per test rapidi da terminale/CI).
   - avvio standard: apre la finestra con **Dear ImGui** mostrando il pannello *"Step 0 - System Verification"* e gli FPS in tempo reale.

---

## 5. Risultati Verificati sulla Macchina Locale

Compilazione con **Ninja** (`RelWithDebInfo`):
- `nvcc` ha compilato `fbm_kernel.cu` generando cubin per **`sm_86`** e **`sm_120`** (`8 registers`, `0 bytes stack frame`, `0 bytes spill`).
- Output ottenuto eseguendo `.\build\hydraulic_erosion.exe --check`:

```text
=== Step 0 Environment Verification ===
CUDA Device      : NVIDIA GeForce RTX 3070 Laptop GPU (sm_86, 8191 MB VRAM)
CUDA Driver/RT   : 13050 / 13050
CUDA Kernel Test : 42 (expected 42)
OpenGL Renderer  : NVIDIA GeForce RTX 3070 Laptop GPU/PCIe/SSE2 (4.5.0 NVIDIA 621.14)
CUDA-GL Interop  : READY
```

---

## 6. Comandi Utili per Compilare ed Eseguire

> **Nota:** su Windows, per usare `cl.exe` (MSVC) e `ninja`, è necessario caricare prima l'ambiente Visual Studio x64 (`vcvars64.bat`).

1. **Riconfigurazione CMake (offline, usando le dipendenze già scaricate in `build/_deps/`):**
   ```powershell
   cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat`" >nul && cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DFETCHCONTENT_UPDATES_DISCONNECTED=ON"
   ```

   ```powershell
   cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" >nul && cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DFETCHCONTENT_UPDATES_DISCONNECTED=ON"
   ```

2. **Compilazione:**
   ```powershell
   cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat`" >nul && cmake --build build -j"
   ```

   ```powershell
   cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" >nul && cmake --build build -j"
   ```
3. **Esecuzione:**
   - Modalità grafica con finestra Dear ImGui:
     ```powershell
     .\build\hydraulic_erosion.exe
     ```
   - Verifica rapida headless da console:
     ```powershell
     .\build\hydraulic_erosion.exe --check
     ```
