# Antigravity Agent Handoff: MacBook Pro (Apple M4 Pro, 24 GB Unified) AI Inference Setup & Lab Integration

## 1. Objective
Set up, verify, benchmark, and tune this **Apple M4 Pro (24 GB)** MacBook Pro as the **fast portable + low-latency local node** of the 3-machine `irritate-slop` inference lab (`https://github.com/temidaradev/irritate-slop`), focusing on:
1. Fast local Metal inference right-sized for **24 GB unified memory** (staying strictly inside the `~16–17 GB` non-swapping GPU budget—dense 7B–14B models and/or compact/SSD-streamed MoE when offline).
2. Comparing **`llama.cpp` Metal** vs. **Strata Metal** (where applicable for the model on disk and macOS version) with real roofline telemetry against M4 Pro's **~273 GB/s** memory bandwidth.
3. Wiring **Autolith** (`~/.config/autolith/init.lisp` from `autolith/init-lab-template.lisp`) so this MacBook seamlessly runs fast local models on the go AND routes heavy 256K–655K requests over LAN to:
   * **Desktop (Arc B580 12 GB + 7800X3D + 32 GB):** `qwen4-35b-a3b` (`256K`–`655K`, `1.3–2.1K tok/s` prefill, `35–42+ tok/s` decode via Strata SYCL).
   * **ThinkPad (Core Ultra 7 255H + Arc 140T + 64 GB):** the beefier high-quant / larger MoE model hosted on the 64 GB ThinkPad.

---

## 2. Known Hardware Profile & Physics Constraints
Treat Apple Silicon unified memory and macOS Metal limits as first-class constraints:

* **SoC:** Apple M4 Pro (**24 GB unified LPDDR5X**, **~273 GB/s** memory bandwidth, Apple Metal GPU + AMX/NEON).
* **Hard Memory Ceiling (CRITICAL):**
  * macOS caps a single Metal app's wired GPU memory (`sysctl iogpu.wired_limit_mb`) at **~75% of RAM (~18 GB)** by default, and macOS itself + browser/editor need **~5–7 GB**.
  * **Target active model + KV + prompt buffers `<= 15–16.5 GB`** to avoid macOS memory compression and SSD swap cliffs!
  * Do **not** blindly crank `iogpu.wired_limit_mb` above ~18–19 GB without user confirmation (can starve macOS WindowServer and stall the system).
* **macOS Version Invariant for Strata Metal (from `Strata/docs/MAC.md`):**
  * **macOS 26+:** Enables MetalPerformancePrimitives (`MPP`) fast prompt kernels (**~10× faster prefill**, ~635 vs ~60 tok/s).
  * **macOS 15:** Strata Metal works, but falls back to decode-window prefill (~10× slower prompt reading). On macOS 15, **`llama.cpp` Metal (`-DGGML_METAL=ON -fa 1`)** is strongly preferred for dense models and fast local prefill!
  * **Always check `sw_vers` in Phase 1** before deciding whether to build Strata Metal.
* **Strata Metal on 24 GB Unified RAM (for MoE packs >16 GB if tested offline):**
  * Strata automatically switches to **SSD expert streaming** when weights + 12 GiB headroom exceed Metal's share (`STRATA_METAL_ARENA_GB`, `STRATA_METAL_PROMPT_CHUNK=1024`, `--ple-io direct`, `STRATA_METAL_WIRE_ARENA=0` below 64 GB, skips MTP to preserve arena RAM).
  * Keep model files on the **internal NVMe SSD** (external drives bottleneck streamed MoE heavily).
  * Note: On 24 GB, **running Qwen4-35B-A3B remotely over LAN on the B580 desktop or 64 GB ThinkPad** will dramatically outperform SSD-streaming it locally!

---

## 3. Strict Agent Operating Rules
1. **Use `https://github.com/temidaradev/irritate-slop` for all code, scripts, and benchmark logs.**
   * **Commit style (STRICT):** Single-line commit subject ONLY (`git commit -m "..."`). **NEVER** include a commit body/description and **NEVER** include `Co-Authored-By:`.
2. **Explain the "why" briefly before non-trivial actions:** State what hardware or systems invariant each step tests.
3. **Keep macOS clean:** Prefer standard Xcode Command Line Tools + Homebrew (`cmake`, `ninja`) or isolated `.venv`; never modify global `sysctl` / launchdaemons without asking first.
4. **Ask before heavy or invasive actions:** Always confirm before downloading models >5 GB or running `sudo sysctl`. First inventory what `.gguf` / `.mlx` / `.strata` models are already on disk!
5. **Report numbers against theory:** Show `pp512`/prompt tok/s, `tg128`/decode tok/s, Metal wired memory (`memory_pressure` / `vm_stat`), and compare decode tok/s against the **273 GB/s** M4 Pro roofline (`273 / Active_Model_GB`).
6. **No silent workarounds:** If Metal compilation, memory pressure, or LAN connectivity fails, stop, diagnose root cause, and propose the cleanest fix.

---

## 4. Phased Execution Plan

### Phase 1: macOS, Hardware, Memory & Local Model Audit (Read-Only)
Inspect and summarize in a concise table:
* macOS version (`sw_vers`), chip & core counts (`sysctl -n machdep.cpu.brand_string hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu hw.memsize`).
* Current Metal wired limit (`sysctl iogpu.wired_limit_mb iogpu.wired_lwm_mb 2>/dev/null`), memory pressure (`memory_pressure`), and internal SSD free space (`df -h /`).
* Toolchain (`xcode-select -p`, `cmake --version`, `ninja --version`, `python3 --version`, `mlx` if installed).
* **Inventory all models already on disk** (`~/models`, `~/.cache/huggingface`, `~/.lmstudio`, `~/.ollama`, etc.).
* **LAN reachability check** to the B580 desktop (`http://<desktop-ip>:8080/health` / `/v1/models`) and ThinkPad (`http://<thinkpad-ip>:8080/health` if running).

### Phase 2: Build `llama.cpp` (Apple Metal + Flash Attention + RPC)
* Clone/build `llama.cpp` inside `irritate-slop` (gitignored `llama.cpp/`):
  ```bash
  cmake -S llama.cpp -B llama.cpp/build -G Ninja \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_RPC=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build llama.cpp/build --config Release -j $(sysctl -n hw.perflevel0.physicalcpu)
  ```
* Verify `llama-bench --list-devices` detects Apple M4 Pro Metal with unified memory (`recommendedMaxWorkingSetSize`).
* *(Optional, ask first)* If running **macOS 26+** and wanting offline Qwen4/MoE streaming, build **Strata Metal** (`Strata/engine/metal`) or test **MLX (`mlx-lm`)** for comparison on dense/compact models.

### Phase 3: Roofline Benchmarks (Local Models Right-Sized for 24 GB)
Using existing models on disk (or after confirming a compact 8B–14B / 30B-A3B-Q3/Q4 download <=15 GB):
1. **Dense Roofline (`llama-bench -ngl 999 -fa 1`):**
   * Measure `d=0` and `d=4096` with `-ctk f16 -ctv f16` vs `-ctk q8_0 -ctv q8_0`.
   * Compare `tg128` against the **273 GB/s** M4 Pro roofline (expect ~70–80% efficiency, e.g., **~40–45 tok/s** on a 5 GB 9B Q4, **~25–30 tok/s** on a 7–9 GB 12B–14B Q4).
2. **Live Server Memory Hygiene (`-np 1`, explicit `-c`, `-ub 2048`):**
   * Verify macOS `memory_pressure` stays green (zero swap growth) with browser/terminal open alongside the server.

### Phase 4: Reproducible Local Server + Multi-Machine Autolith Config
* Create `scripts/serve_mac.sh` binding local Metal `llama-server` on `0.0.0.0:8080` (or `127.0.0.1:8081` if reserving `:8080` for SSH tunnel/proxy) with `-ngl 999 -fa on -ctk q8_0 -ctv q8_0 -np 1 --metrics --jinja`.
* Install `~/.config/autolith/init.lisp` based on `autolith/init-lab-template.lisp` registering:
  * `local-mac` (fast offline local 9B–14B model on M4 Pro)
  * `desktop-b580` (`qwen4-35b-a3b` 256K & `qwen4-35b-a3b-655k` 655K on the B580 desktop over LAN)
  * `thinkpad-64gb` (the beefier model hosted on the 64 GB ThinkPad over LAN)
* Verify end-to-end streaming completions from this MacBook to BOTH local Metal and the B580 desktop over LAN using `scripts/bench_openai_api.py`.
* Record results in `benchmarks/results-macbook.md`, commit (single-line subject, no body/co-author), and push to `irritate-slop`.

---

## 5. Expected Final Summary From Agent
1. **MacBook System Audit Table** (macOS version, M4 Pro P/E cores, `iogpu.wired_limit_mb`, SSD free space, local models found, LAN reachability to desktop/ThinkPad).
2. **Benchmark Results Table** (model, quant, backend, KV quant, depth, wired RAM GB, `pp`, `tg`, % of 273 GB/s roofline).
3. **Final Launch & Autolith Commands** showing how to switch cleanly between local M4 Pro models, B580 desktop `qwen4-35b-a3b`, and the 64 GB ThinkPad's beefier model.
