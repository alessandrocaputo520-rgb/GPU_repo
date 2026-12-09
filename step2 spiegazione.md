# Step 2 — Spiegazione Dettagliata: CPU Baseline (Sequenziale & OpenMP), GPU Naive (`atomicAdd` + `cuRAND`) e Validazione Numerica

Questo documento descrive nel dettaglio tutto ciò che è stato implementato, compilato e verificato nello **Step 2** del progetto **CUDA-Accelerated Hydraulic Erosion for Real-Time Procedural Terrain Generation**.

---

## 1. Obiettivo dello Step 2
L'obiettivo dello Step 2 è implementare e validare i primi due livelli esecutivi dell'algoritmo di erosione idraulica Lagrangiana (Beyer, 2015; Olsen, 2004) sullo stesso modello fisico:
1. **CPU Baseline (`Sequential` & `OpenMP`)** in `src/cpu/erosion_cpu.cpp`, usata sia come riferimento prestazionale per gli speedup sia come *ground truth* numerica per **RMSE** e **conservazione della massa**.
2. **GPU Naive (`Global Memory + Atomics`)** in `src/cuda/erosion_naive.cu`, con mapping diretto *1 thread = 1 droplet*, accessi in Global Memory lineare, `atomicAdd()` in virgola mobile, parametri fisici e pesi brush in `__constant__` memory, PRNG **`cuRAND`** (`curand_kernel.h`) di default più modalità **PCG deterministica** per il confronto 1-a-1 contro la CPU, e riduzione esatta degli step in `__shared__` memory.
3. **Modulo Metriche (`src/common/metrics.h`)**: timer via `cudaEvent_t` / `std::chrono`, throughput normalizzato (**Million droplet-steps/sec**), costo per step (**ns/step**), **heightmap RMSE**, **errore relativo di conservazione della massa** ed export CSV.
4. **Visualizzazione Acqua & Sorgenti Fisse (`d_waterMap`, `terrain.frag`, `src/main.cpp`)**: accumulo idrico opzionale in VRAM con decadimento esponenziale framerate-indipendente (`decayWaterMapGPU`), rendering nello shader GLSL (terreno bagnato, acque basse/profonde, schiuma, Fresnel) e selettore GUI tra **Pioggia Uniforme** e **Sorgenti Fisse** (`1..8` sorgenti posizionabili automaticamente sulle cime).
5. **Stabilità Fisica in World-Space (`SimParams`, CPU & GPU Naive)**: calibrazione dei parametri per heightmap in world units (`cellSize ≈ 1.0`), erosione bedrock-safe conservativa della massa (`maxErodePerStep`, `maxDropletSpeed`) anti-stalattiti e **Live Erosion** indipendente dal framerate (`Gocce / Secondo`).

---

## 2. File Creati e Modificati nello Step 2

```text
GPU_repo/
├── CMakeLists.txt                   # Aggiunti erosion_cpu.cpp ed erosion_naive.cu ad entrambi i target
├── shaders/
│   ├── terrain.vert                 # Aggiunto attributo aWater -> vWater
│   └── terrain.frag                 # Shading terreno bagnato, rivoli d'acqua, schiuma, Fresnel
└── src/
    ├── common/
    │   ├── erosion_params.h         # WaterSpawnMode, WaterSource, TerrainVertex.water, SimParams calibrati
    │   └── metrics.h                # ErosionRunStats, AccuracyMetrics, RMSE, mass conservation, CSV export
    ├── cpu/
    │   ├── erosion_cpu.h            # Dichiarazioni runErosionCpuSequential / runErosionCpuOpenMP (+ waterMap)
    │   └── erosion_cpu.cpp          # Pipeline Lagrangiana a 3 fasi (Sequenziale + OpenMP atomic, bedrock-safe)
    ├── cuda/
    │   ├── cuda_kernels.h           # Aggiunte runErosionGpuNaive(...) e decayWaterMapGPU(...)
    │   ├── erosion_naive.cu         # Kernel GPU Naive (Global Memory + atomicAdd + cuRAND/PCG + shared reduction)
    │   └── mesh_interop.cu          # Filtro 5-punti di d_waterMap in TerrainVertex + kernel decayWaterMapKernel
    ├── gl/
    │   └── terrain_mesh.cpp         # Attributo OpenGL location=2 per aWater
    ├── bench_main.cpp               # Esteso con --check Step 2 (incluso controllo H[min,max,mean]) e --sanitizer-smoke
    └── main.cpp                     # Live Erosion (gocce/sec), switch Tier, Sorgenti Fisse, Water UI, Validazione RMSE
```

---

## 3. Dettaglio Tecnico dei Moduli Implementati

### 3.1 Pipeline Fisica Lagrangiana (3 Fasi)
Sia la CPU Baseline sia la GPU Naive eseguono esattamente le stesse 3 fasi per ogni goccia (`maxSteps = 64`):
1. **Spawn & Slope Lookup**:
   - Ogni goccia nasce dentro il dominio sicuro $[R, N - 1 - R)$ dove $R \in \{1, 2\}$ è il raggio del brush (`3×3` o `5×5`).
   - Alla posizione continua $(x, y)$ dentro la cella $(i, j) = (\lfloor x \rfloor, \lfloor y \rfloor)$ con frazioni $(u, v) = (x - i, y - j)$, altezza e gradiente vengono interpolati bilinearmente dai 4 corner $(h_{00}, h_{10}, h_{01}, h_{11})$:
     $$g_x = (h_{10} - h_{00})(1 - v) + (h_{11} - h_{01})v, \qquad g_y = (h_{01} - h_{00})(1 - u) + (h_{11} - h_{10})u$$
2. **Advection & Evaporation**:
   - Direzione aggiornata con inerzia: $\mathbf{d} \leftarrow \text{normalize}(\mathbf{d} \cdot \text{inertia} - \mathbf{g} \cdot (1 - \text{inertia}))$ (con fallback ad angolo casuale se $\|\mathbf{d}\| \approx 0$).
   - Passo unitario $\mathbf{p}_{\text{new}} = \mathbf{p} + \mathbf{d}$ e controllo rigoroso dei bordi (`cell >= R && cell < N - 1 - R`).
   - Calcolo di $\Delta h = h_{\text{new}} - h_{\text{old}}$ e capacità di trasporto:
     $$C = \max(-\Delta h,\, \text{minSlope}) \cdot v \cdot w \cdot \text{sedimentCapacityFactor}$$
   - Aggiornamento cinematico $v \leftarrow \sqrt{\max(0, v^2 - \Delta h \cdot g)}$ ed evaporazione $w \leftarrow w \cdot (1 - \text{evapRate})$.
3. **Erosion & Deposition**:
   - **Deposizione** (se $\text{sediment} > C$ oppure $\Delta h > 0$): la quantità $\Delta s$ viene sottratta dal sedimento della goccia e distribuita bilinearmente sui 4 corner della cella $(i, j)$ tramite pesi $((1-u)(1-v), u(1-v), (1-u)v, uv)$.
   - **Erosione bedrock-safe & anti-stalattiti** (altrimenti): la quantità nominale $\Delta e = \min((C - \text{sediment}) \cdot \text{erodeSpeed},\, -\Delta h)$ viene limitata a `maxErodePerStep` (`0.08f` di default); per ciascuna cella del brush $(2R+1)^2$ il prelievo effettivo è limitato a $\max(0, H[x,y])$ e viene accumulato esattamente in `actualEroded` prima di aggiungerlo al sedimento della goccia (`sediment += actualEroded`), impedendo stalattiti negative, collassi del terreno ed errori di massa. La velocità è limitata a `maxDropletSpeed` (`4.0f` di default) e i parametri fisici sono calibrati per heightmap in world units (`gravity = 1.5`, `sedimentCapacityFactor = 1.5`, `erodeSpeed = 0.08`, `depositSpeed = 0.15`, `evapRate = 0.03`).

### 3.2 CPU Baseline: Sequenziale & OpenMP (`src/cpu/erosion_cpu.cpp`)
- Parte sempre da una copia della heightmap generata su GPU, evitando duplicazioni dei preset tra CPU e GPU.
- Usa lo stesso **stateless PCG hash** (`pcg_hash`) condiviso via header `erosion_params.h` (`__host__ __device__`).
- Implementata tramite `template <bool UseAtomic>` per evitare duplicazione di codice tra sequenziale e OpenMP:
  - In modalità OpenMP usa `#pragma omp parallel for schedule(dynamic, 1024)` e `#pragma omp atomic` sugli aggiornamenti `+=` / `-=` della heightmap.
  - Rispetta i vincoli di **MSVC OpenMP 2.0** (indice di ciclo `int` con segno e accumulatori di riduzione `long long` e `double`).

### 3.3 GPU Naive (`src/cuda/erosion_naive.cu`)
- **Constant Memory**: `c_simParams` (`SimParams`) e `c_brushWeights[25]` (pesi radiali normalizzati calcolati su host con `computeRadialBrushWeights`) sono caricati in `__constant__` memory prima del lancio.
- **Template `<bool UsePcg>` (`cuRAND` vs `PCG`)**:
  - **`erosionNaiveKernel<false>` (default)**: usa `curandState` (XORWOW) con `curand_init(seed + dropletId, 0ULL, 0ULL, &state)` (sequenza `0` per evitare il lento *skipahead* matriciale) e `curand_uniform`. Questo isola il costo di registri e stato di `cuRAND` per il confronto diretto su Nsight Compute contro lo Step 3.
  - **`erosionNaiveKernel<true>` (`useDeterministicPcgInNaive = true`)**: usa `pcg_hash` così ogni goccia nasce alle identiche coordinate della CPU, permettendo la validazione **RMSE 1-a-1** degli effetti di `atomicAdd` e arrotondamento floating-point.
- **Global Memory + Atomics**: letture dirette su `d_heightmap` e scritture concorrenti con `atomicAdd(&d_heightmap[idx], delta)`.
- **Riduzione in `__shared__` Memory**: blocchi da `256` thread accumulano in `s_steps[256]` e `s_sediment[256]` il numero reale di step eseguiti e il sedimento ancora sospeso a fine vita di ogni goccia, riducendolo con una *tree reduction* per blocco prima di un'unica `atomicAdd` globale dal thread `0`.
- **Statistiche di compilazione `ptxas`:**
  - `erosionNaiveKernel<false>` (**`cuRAND`**):
    - `sm_86` (RTX 3070): **48 registri**, `32` byte stack frame, `0` byte spill, `3072` byte smem (`218048` byte gmem per tabelle `cuRAND`).
    - `sm_120` (RTX 5060): **46 registri**, `56` byte stack frame, `0` byte spill, `3072` byte smem.
  - `erosionNaiveKernel<true>` (**`PCG`**):
    - `sm_86` (RTX 3070): **40 registri**, `32` byte stack frame, `0` byte spill, `3072` byte smem.
    - `sm_120` (RTX 5060): **45 registri**, `56` byte stack frame, `0` byte spill, `3072` byte smem.
  - Già nella sola versione Naive, sostituire `cuRAND` con il PCG riduce i registri per thread (soprattutto su Ampere **48 $\rightarrow$ 40**) ed elimina le tabelle globali `cuRAND`.

### 3.4 Visualizzazione Acqua & Sorgenti Fisse (`d_waterMap`, `terrain.frag`, `main.cpp`)
- **Mappa idrica opzionale (`d_waterMap`)**: quando passata (`nullptr` nei benchmark headless puri così da non introdurre overhead), ogni goccia accumula `water * 0.08f` lungo il proprio percorso; `updateTerrainMeshKernel` esegue uno smoothing a 5 punti nel campo `TerrainVertex::water` (32 byte/vertice) e `decayWaterMapGPU` applica un decadimento framerate-indipendente ($\propto 0.25^{\Delta t}$) in *Live Erosion*.
- **Shader GLSL (`terrain.frag`)**: applica oscuramento da suolo bagnato, colore acque basse/profonde, schiuma bianca sui pendii ripidi, riflesso Fresnel del cielo e speculare solare.
- **Sorgenti Fisse vs Pioggia Uniforme**: la GUI permette di scegliere tra *Pioggia Uniforme* (default per `BM-01`..`BM-06`) e *Sorgenti Fisse* (`1..8` sorgenti distribuite su disco con posizionamento automatico sulle cime tramite `autoPlaceWaterSourcesOnPeaks()`), mantenendo l'identica distribuzione tra CPU e GPU.
- **Live Erosion framerate-indipendente**: usa un accumulatore guidato da `Gocce / Secondo` (`2.000`–`500.000`, default `30.000`) con `dt` limitato, evitando che frame rate elevati consumino l'intero rilievo in pochi secondi.

### 3.5 Conservazione della Massa & Metriche (`src/common/metrics.h`)
- Poiché nessuna goccia esce dal bordo attivo (`cellX < radius || cellX >= N - 1 - radius` interrompe il ciclo prima di erodere/depositare) e i pesi bilineari / radiali sommano a $1.0$, la massa totale del sistema si conserva esattamente a meno degli arrotondamenti `float`:
  $$\sum_{x, y} H_{\text{final}}(x, y) + \sum_{i=1}^{M} \text{sediment}_{\text{final}, i} \approx \sum_{x, y} H_{\text{initial}}(x, y)$$
- `computeValidationMetrics(...)` verifica che tutti i texel siano finiti (`std::isfinite`), calcola `absMassError`, `relMassError`, `rmse` e `maxAbsError`.

---

## 4. Risultati Verificati sulla Macchina Locale (`RTX 5060 Laptop GPU`, `sm_120`)

### 4.1 Runner Headless (`.\build\hydraulic_erosion_bench.exe --check`)
```text
=== Headless Step 2 Verification (CPU Baseline + GPU Naive + Mass/RMSE) ===
[Validation BM-01: Smooth Hills 1024x1024, 250k droplets, 3x3]
  CPU Sequential     |  557.971 ms |   15356933 steps |  27.52 Msteps/s |  36.33 ns/step | relMassErr=2.90e-10 | finite=yes
  CPU OpenMP         |  101.890 ms |   15358047 steps | 150.73 Msteps/s |   6.63 ns/step | spSeq= 5.48x | rmse=6.9298e-03 | relMassErr=3.40e-10
  GPU Naive (PCG)    |    6.855 ms |   15360234 steps | 2240.88 Msteps/s |   0.45 ns/step | spSeq= 81.40x | spOmp=14.86x | rmse=8.0451e-03 (max=2.7215e-01) | relMassErr=7.12e-11
  GPU Naive (cuRAND) |    6.761 ms |   15336761 steps | 2268.39 Msteps/s |   0.44 ns/step | spSeq= 82.53x | spOmp=15.07x | H[29.68, 63.78, 48.13] | relMassErr=5.66e-11
[Stress BM-03: Alpine Ridges 1024x1024, 500k droplets, 5x5 (25 atomics/step)]
  GPU Naive (cuRAND) |   26.254 ms |   30892692 steps | 1176.68 Msteps/s |   0.85 ns/step | spSeq=  0.00x | spOmp= 0.00x | H[60.68, 165.66, 109.46] | relMassErr=4.45e-07
[Stress BM-05: Volcanic Crater 2048x2048, 1M droplets, 5x5]
  GPU Naive (cuRAND) |   55.260 ms |   61681722 steps | 1116.21 Msteps/s |   0.90 ns/step | spSeq=  0.00x | spOmp= 0.00x | H[18.27, 215.38, 89.12] | relMassErr=6.59e-08
[Stress BM-06: HPC Headless 4096x4096, 2M droplets, 5x5]
  GPU Naive (cuRAND) |  122.969 ms |  126495489 steps | 1028.68 Msteps/s |   0.97 ns/step | spSeq=  0.00x | spOmp= 0.00x | H[21.94, 266.26, 109.84] | relMassErr=4.57e-08
Headless Step 2 Verification: PASSED
```
- Su **BM-01** (`1024×1024`, 250k gocce, brush `3×3`): GPU Naive raggiunge **~82.5×** sulla CPU sequenziale e **~15.1×** su CPU OpenMP (16 thread), con `rmse = 8.05e-03` contro la CPU sequenziale, quota media praticamente invariata (`48.14` $\rightarrow$ `48.13`) ed errore relativo di massa $5.66 \times 10^{-11}$.
- Su **BM-03** (`5×5`), **BM-05** (`2048²`) e **BM-06** (`4096²`, 2M gocce) nessuna stalattite negativa (`minH` resta positivo e coerente con la mappa iniziale) e il throughput cala da **2268 Msteps/s** a **1028–1176 Msteps/s** per via delle 25 scritture atomiche per step, motivando direttamente l'ottimizzazione **Step 3** (2D Texture Memory + Checkerboard Spatial Batching).

### 4.2 Verifica Memoria CUDA (`compute-sanitizer --tool memcheck`)
Eseguendo `compute-sanitizer --tool memcheck .\build\hydraulic_erosion_bench.exe --sanitizer-smoke` (che esercita `3×3`, `5×5`, `cuRAND`, `PCG`, `FixedSources + d_waterMap`, riduzione `__shared__` e `atomicAdd`):
```text
Sanitizer Smoke Test: PASSED
========= ERROR SUMMARY: 0 errors
```

### 4.3 Viewer OpenGL + Interop (`.\build\hydraulic_erosion.exe --check`)
```text
[Step2 BM-01 3x3 cuRAND] droplets=100000 | erosion=3.031 ms (2026.18 Msteps/s) | interop=0.233 ms | relMassErr=2.59e-10 | GL err: 0x0
[Step2 BM-03 5x5 PCG] droplets=100000 | erosion=6.147 ms (1012.56 Msteps/s) | interop=0.195 ms | relMassErr=1.19e-07 | GL err: 0x0
[Step2 Water BM-02 FixedSources] droplets=50000 | erosion=2.626 ms | maxWater=87.367 | relMassErr=1.73e-07 | GL err: 0x0
Step 1 + Step 2 Verification: PASSED
```

---

## 5. Comandi Utili per Compilare, Verificare e Profilare
- **Compilazione completa (Windows + Ninja + VS Community):**
  ```powershell
  cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" >nul && cmake --build build -j"
  ```
- **Compilazione Headless HPC (Linux / Politecnico):**
  ```bash
  cmake -B build_hpc -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_GUI=OFF -DCMAKE_CUDA_ARCHITECTURES=native
  cmake --build build_hpc -j
  ```
- **Verifica automatica completa (CPU + GPU + Mass/RMSE + 4096×4096):**
  ```powershell
  .\build\hydraulic_erosion_bench.exe --check
  ```
- **Benchmark mirato per singolo scenario/tier:**
  ```powershell
  .\build\hydraulic_erosion_bench.exe --benchmark BM-02 --tier all
  .\build\hydraulic_erosion_bench.exe --benchmark BM-06 --tier gpu_naive
  ```
- **Controllo accessi memoria & race con `compute-sanitizer`:**
  ```powershell
  compute-sanitizer --tool memcheck .\build\hydraulic_erosion_bench.exe --sanitizer-smoke
  ```
- **Finestra 3D interattiva con Live Erosion & Validazione RMSE:**
  ```powershell
  .\build\hydraulic_erosion.exe
  ```
