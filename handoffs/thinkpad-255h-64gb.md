# Antigravity Agent Handoff: ThinkPad (Core Ultra 7 255H + Arc 140T + 64 GB) AI Inference Setup & Tuning

## 1. Objective
Set up, verify, benchmark, and tune this **64 GB ThinkPad** as the **high-memory-capacity node** of the 3-machine `irritate-slop` inference lab (`https://github.com/temidaradev/irritate-slop`), focusing on:
1. Running the **beefier model already on this ThinkPad** (higher-quant Qwen4-35B-A3B such as Q5/Q6/Q8 or a larger MoE that exceeds the desktop B580's 12 GB VRAM + 32 GB RAM envelope) fully resident in 64 GB unified memory.
2. Comparing **Strata SYCL (UMA mode for Arc 140T)** vs. **`llama.cpp` (Mesa ANV Vulkan + CPU hybrid)** with real roofline telemetry (bandwidth, TTFT, prefill tok/s, decode tok/s, RAM headroom).
3. Serving an OpenAI-compatible (and Anthropic-compatible, under Strata) LAN endpoint on `:8080` so the **B580 desktop** and **24 GB M4 Pro MacBook** can hand off requests to this ThinkPad's beefier model, and wiring Autolith (`autolith/init-lab-template.lisp`) across all 3 lab machines.

---

## 2. Known Hardware Profile & Physics Constraints
Treat these Arrow Lake-H + UMA invariants as first-class engineering constraints—do **not** copy discrete-GPU (`bmg-g21`) defaults from the B580 desktop:

* **CPU:** Intel Core Ultra 7 255H (**Arrow Lake-H**, hybrid **6 P-cores + 8 E-cores + 2 LPE-cores = 16 logical threads**, no Hyper-Threading, **AVX2 + AVX_VNNI**, **no AVX-512**).
  * **Critical hybrid-core trap (Strata `#3262`):** Running workers across all 15–16 threads puts compute on the 2 low-power LPE cores (`cpu_lowpower`), degrading decode by **~35%**!
  * **Thread rule:** Always sweep **P-cores only (`-t 6`)** vs. **P + E cores (`-t 9` / `-t 10` / `--pool-affinity auto`)** — never `-t 16`.
* **iGPU:** Intel Arc 140T (**Xe-LPG+**, PCI ID **`8086:7d51`**, 8 Xe cores with XMX, **UMA unified memory** sharing system RAM).
  * **Not Battlemage!** Do **NOT** pass `AOT=bmg-g21` or `AOT=bmg-g31` when compiling Strata SYCL. Build **SPIR-V JIT** (leave `AOT` empty) and set **`SYCL_CACHE_PERSISTENT=1`** (verified safe on `7d51` so SPIR-V kernels cache across restarts).
  * **Critical UMA rules (`xe` driver, kernel 6.12+):**
    * **`STRATA_UMA=1`** (or auto-detected via Level Zero integrated flag): treats RAM + GPU as **one** pool (`MemAvailable + GPUReclaim - STRATA_UMA_HEADROOM_GIB`).
    * **NO second pinned mirror copy in RAM!** With `--expert-cache auto --stream-experts` on UMA, Strata places experts once in the shared pool with zero double-copy overhead.
    * **`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`**: mandatory on Intel iGPU so single allocations exceed 4 GiB cleanly.
    * **`STRATA_WINDOW_SYNC=1`**: mandatory on Arc 140T (`xe`) to prevent the known first-window-after-prefill stall (automatic on iGPU in current Strata, verify in logs).
    * **`STRATA_NO_MULTI_GR=1`**: matches `Strata/engine/sycl/serve/strata-sycl-native.sh`.
    * **`STRATA_UMA_PREFILL_BORROW=0`** (default on UMA): uses exact owned prefill buffers instead of cache-slot borrowing.
    * **`--ple-io direct`**: keeps any large PLE/n-gram shard (e.g., 10.7–28.8 GB `per_layer_token_embd`) on NVMe via direct I/O so it **never** consumes RAM or Linux page cache.
* **Memory:** **64 GB unified RAM** (~52–56 GB safely usable with `STRATA_UMA_HEADROOM_GIB=6`–`8`).
  * Memory bandwidth is the hard decode roofline for both CPU and Arc 140T iGPU (typically **~70–105 GB/s** sustained depending on DDR5-5600 vs LPDDR5X-7467/8400 configuration). **Measure it first** in Phase 2!
* **Storage:** Internal NVMe SSD. Keep models on the internal NVMe (especially for `--ple-io direct`).

---

## 3. Strict Agent Operating Rules
1. **Use `https://github.com/temidaradev/irritate-slop` for all code, scripts, and benchmark logs.**
   * **Commit style (STRICT):** Single-line commit subject ONLY (`git commit -m "..."`). **NEVER** include a commit body/description and **NEVER** include `Co-Authored-By:`.
2. **Explain the "why" briefly before non-trivial actions:** State what hardware or systems invariant each step tests.
3. **Keep the host OS clean:** Detect the distro first (NixOS vs Arch/Fedora/Ubuntu). Prefer Mesa ANV Vulkan on host and isolate Intel oneAPI SYCL inside Docker (`--device /dev/dri --ipc=host --ulimit memlock=-1`) rather than scattering proprietary Intel packages across the host.
4. **Ask before heavy or invasive actions:** Always confirm before downloading >5 GB models or editing system-wide configs (`/etc/nixos/`, kernel params, udev, sysctl). First inspect what models are already on disk!
5. **Report numbers against theory:** For every benchmark, show `pp` (prefill), `tg` (decode), `MemAvailable`, `GPUActive`, `SwapUsed`, and compare decode tok/s against the measured RAM bandwidth roofline (`Measured_GBps / Active_Model_GB`).
6. **No silent workarounds:** If a driver, permission, or GPU fault occurs, inspect `journalctl -k` / engine logs, explain root cause, and propose the cleanest fix.

---

## 4. Phased Execution Plan

### Phase 1: Host, Kernel, GPU & Local Model Audit (Read-Only)
Inspect and summarize in a concise table:
* Distro, kernel version (`uname -a`, `/etc/os-release`), container runtime (`docker`/`podman`).
* GPU driver binding (`xe` vs `i915`), PCI ID (`8086:7d51`), `/dev/dri/renderD*` permissions & user groups (`render`, `video`).
* Vulkan stack (`vulkaninfo --summary` — confirm Mesa ANV exposes Arc 140T and `VK_KHR_cooperative_matrix`).
* CPU hybrid topology (`lscpu -e`, `/sys/devices/cpu_core/cpus`, `/sys/devices/cpu_atom/cpus`, `/sys/devices/cpu_lowpower/cpus` if present).
* RAM speed/type (`free -h`, `dmidecode -t memory` if permitted), swap, NVMe free space, and **inventory all existing `.gguf` / `.strata` models already on disk** so we use the user's beefier model with zero unnecessary downloads.

### Phase 2: Unified Memory Bandwidth & Core-Topology Baseline
* Build and run `benchmarks/mem_bw.c` from `irritate-slop` (note: compile with `-march=native` — Arrow Lake uses AVX2, no AVX-512; adapt or add an AVX2 read loop if `mem_bw.c` requires `__AVX512F__`, keeping x86_64 AVX-512 support intact for the desktop!).
* Sweep thread counts pinned to:
  * P-cores only (`-t 6`)
  * P + E cores (`-t 10` / `-t 14`)
  * All threads incl. LPE (`-t 16`)
* Record sustained read GB/s, STREAM Triad GB/s, and random DRAM latency — this establishes the true decode roofline for this ThinkPad.

### Phase 3: Build `llama.cpp` (Vulkan) & Strata SYCL (SPIR-V JIT for Arc 140T)
1. **`llama.cpp` (Mesa ANV Vulkan + native Arrow Lake):**
   ```bash
   cmake -S llama.cpp -B llama.cpp/build -G Ninja \
     -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_RPC=ON \
     -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
     -DCMAKE_BUILD_RPATH='$ORIGIN' -DCMAKE_BUILD_TYPE=Release
   cmake --build llama.cpp/build --config Release -j 10
   ```
2. **Strata SYCL (isolated Docker `strata-sycl-dev`, SPIR-V JIT — NO `AOT=bmg-*`):**
   * Inspect which model family is on disk (`qwen4exp` -> `STRATA_GEOMETRY=q4_lite`; `Qwen3.8-Flash-Next` -> default `flash_next`).
   * Compile with `AOT=""` (`BUILD_DIR=/work/Strata/build-sycl-igpu`, `I8_ESIMD=OFF` if Xe-LPG+ lacks Xe2 DPAS — check `CMakeLists.txt` `AUTO` handling first!).
   * Verify `sycl-ls` inside the container detects `Intel(R) Arc(TM) 140T` over Level-Zero V2 non-root.
   * Prepare the model's Strata pack (`prepare_qwen4_strata.sh` for Qwen4 GGUFs, including `qwen4_strp_ranks.bin` + `blk.40` MTP drafter if present).

### Phase 4: Head-to-Head Benchmark (`llama.cpp` Vulkan vs. Strata SYCL UMA)
Using the ThinkPad's existing beefier model (and `scripts/bench_openai_api.py --sizes short,4k,16k`):
1. **`llama.cpp` Vulkan baseline:**
   * Test full GPU offload (`-ngl 999 -fa 1 -ctk q8_0 -ctv q8_0` and `q4_0` for long context) vs. CPU-only/hybrid (`-t 6` vs `-t 10`, `--load-mode none` vs `mmap`), verifying we stay safely under `~54 GiB` RAM with zero swap thrashing.
2. **Strata SYCL UMA (`Arc 140T`):**
   * Run with `--expert-cache auto --stream-experts --ple-io direct`, `STRATA_UMA=1`, `STRATA_UMA_HEADROOM_GIB=6`, `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`, `SYCL_CACHE_PERSISTENT=1`, `STRATA_WINDOW_SYNC=1`, `STRATA_NO_MULTI_GR=1`, `STRATA_STAGER_THREADS=8`, `--pool-affinity auto`.
   * Verify in engine logs that **100% of experts fit in one UMA pool with zero mirror double-copy** (or record exact split if the model exceeds ~54 GB).
   * Compare `MTP=on` (`--spec 3 --spec-min-p 0.5`) vs `MTP=off`, `int8` vs `q4_0` KV, and context scaling (`128K` / `256K` / `512K`).

### Phase 5: Reproducible LAN Server & Cross-Machine Handoff Wiring
* Add ThinkPad-specific scripts (`scripts/serve_thinkpad.sh` or `scripts/serve_strata_thinkpad.sh`) bound to `0.0.0.0:8080` with a clear model alias (e.g., `qwen4-35b-a3b-q6` or matching the exact beefier model on disk).
* Verify `/v1/models` and `/v1/chat/completions` respond cleanly from localhost and LAN (and document firewall port `8080`).
* Update `autolith/init-lab-template.lisp` with the ThinkPad's model alias + context window, record all measured numbers in `benchmarks/results-thinkpad.md`, commit (single-line subject, no body/co-author), and push to `irritate-slop`.

---

## 5. Expected Final Summary From Agent
1. **ThinkPad System Audit Table** (kernel, `xe`/`i915`, Arc 140T `7d51`, Vulkan, P/E/LPE core map, measured RAM read GB/s & latency, models found on disk).
2. **Benchmark Comparison Table** (`llama.cpp` Vulkan vs. Strata SYCL UMA: model, quant, context, KV fmt, RAM used/`MemAvail`, `pp`, `tg`, % of measured RAM roofline).
3. **Final Launch Commands** for this ThinkPad's server + exact Autolith command to call it locally or from the B580 desktop / M4 Pro MacBook.
