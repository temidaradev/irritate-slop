# ThinkPad E16 Gen 3 — Verified Hardware & Roofline Telemetry

Measured on **NixOS 27.05 (Linux 7.3.9)**, **Intel Core Ultra 7 255H** (Arrow Lake-H, 6 P-cores `0–5` + 8 E-cores `6–13` + 2 LPE-cores `14–15`, AVX2 + AVX_VNNI, no AVX-512), **Intel Arc 140T iGPU** (`8086:7d51`, Xe-LPG+, compute capability `12.74.4`, Mesa `26.3.3` ANV Vulkan `47,400 MiB` UMA, `i915` kernel driver currently bound; `xe` NixOS specialisation available), **64 GB DDR5-5600 unified RAM** (`61 GiB` usable), `llama.cpp` `fd36a77` (Vulkan + native Arrow Lake), and `Niko1221/Strata` `0.1.96` SYCL (`build-sycl-q4lite-igpu`, SPIR-V JIT, `I8_ESIMD=OFF`, Level Zero V1).

## 1. System Audit & Local Model Inventory

| Component | Verified Value |
| :--- | :--- |
| **OS / Kernel** | NixOS 27.05 (Axolotl), Linux `7.3.9` |
| **CPU Topology** | Core Ultra 7 255H: P-cores `0–5` (5.1 GHz), E-cores `6–13` (4.4 GHz), LPE-cores `14–15` (2.5 GHz) |
| **GPU / Driver** | Intel Arc 140T (`8086:7d51`), `i915` active (`xe` specialisation configured), `/dev/dri/card1` + `renderD128` |
| **Vulkan / Level Zero** | Mesa `26.3.3` ANV (`47,400 MiB` UMA, `VK_KHR_cooperative_matrix`), Level Zero `1.18.40734+8` in `strata-sycl-dev` |
| **RAM / Storage** | `61 GiB` RAM (`~53–54 GiB` available), `15 GiB` swap, `297 GiB` free on internal NVMe |
| **Network** | LAN `192.168.1.41`, Tailscale `100.68.159.18` (open TCP `8080` in NixOS firewall for LAN clients) |
| **Local Models** | `~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` (`35.92 GiB`, `qwen4exp`, `Q5_0` PLE `13.1 GiB`, mixed `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` experts, `Q8_0` dense, in-file `blk.40` `Q8_0` MTP)<br>`~/models/qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`240 MiB`, `395M` block-diffusion drafter)<br>`~/models/flint-v1.1/Flint-v1.1-F4.gguf` (`22.8 GiB`) |

## 2. Unified Memory Bandwidth & Core-Topology Baseline (`benchmarks/mem_bw.c`)

Working set: **1024 MiB** pure AVX2 read (>40× 24 MiB L3), **3 × 512 MiB** STREAM, **512 MiB** 128 B pointer-chase (2 MiB THP), hybrid tier-ordered (`P-cores 0–5 -> E-cores 6–13 -> LPE-cores 14–15`):

| Threads (Cores) | Pure Read (GB/s) | Pure Read (GiB/s) | STREAM Copy (GB/s) | STREAM Triad (GB/s) | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `1` (`0`) | 26.11 | 24.32 | — | — | Single P-core |
| `4` (`0–3`) | 67.40 | 62.77 | — | — | 4 P-cores |
| **`6` (`0–5`)** | **80.57** | **75.04** | **53.83** | **60.50** | **Peak (~90% of DDR5-5600 `89.6 GB/s` theoretical)** |
| `8` (`0–7`) | 70.08 | 65.27 | 53.96 | 59.36 | Mixing E-cores drops static-chunk read BW by -13% |
| `10` (`0–9`) | 67.15 | 62.54 | 47.06 | 51.02 | P-cores stall on slower E-cores at barrier |
| `14` (`0–13`) | 69.97 | 65.16 | 49.25 | 53.96 | All P + E cores |
| `16` (`0–15`) | 74.42 | 69.31 | 51.99 | 56.98 | Includes 2 LPE cores (avoid for inference) |

- **Random DRAM latency:** **131.56 ns**
- **Single-token unspeculated decode roofline for `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M`:**
  - Active streamed bytes/tok ≈ **`~3.4 GB`** (`~2.75 GB` dense `Q8_0` attention/GDN/shared/lm_head + `~0.64 GB` for 8/256 active routed experts; `13.1 GiB` `Q5_0` PLE is lookup-only).
  - Hard 1-tok/step ceiling: `80.57 / 3.4 ≈ 23.7 tok/s` (realistic non-speculative GPU target `~14–18 tok/s`).

## 3. `llama.cpp` Vulkan & Hybrid Microbenchmarks (`llama-bench`, `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M`)

| Configuration | `COOPMAT` | Threads (`mask`) | `ubatch` | Depth | `pp` (tok/s) | `tg64` (tok/s) | % 1-tok Roofline | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Full GPU (`-ngl 999 -ot per_layer_token_embd=CPU`) | **OFF** | `6` (`0x3f`) | `512` | `d=0` | **233.56** (`pp512`) | **14.84** | **62.6%** | Baseline full GPU |
| Full GPU (`-ngl 999 -ot per_layer_token_embd=CPU`) | **OFF** | `6` (`0x3f`) | `2048` | `d=0` | **248.46** (`pp2048`) | **14.85** (`14.04`) | **62.7%** | Best `llama.cpp` microbench |
| Full GPU (`-ngl 999 -ot per_layer_token_embd=CPU`) | **OFF** | `6` (`0x3f`) | `2048` | `d=4096` | **189.22** (`pp2048`) | **14.13** | **59.6%** | Flat decode at 4K depth |
| Full GPU (`-ngl 999 -ot per_layer_token_embd=CPU`) | ON | `6` (`0x3f`) | `512` | `d=0` | `54.85` (`pp512`) | `13.69` | 57.8% | **4.3× prefill regression on Mesa ANV `7d51`** |
| Hybrid (`MoE + PLE` on CPU) | OFF | `6` (`0x3f`) | `2048` | `d=0` | `186.60` (`pp512`) | **0.97** | 4.1% | **Do NOT use desktop hybrid split on ThinkPad UMA!** |
| Pure CPU (`-ngl 0`) | n/a | `6` (`0x3f`) | `2048` | `d=0` | `125.97` (`pp512`) | `<1.0` | <4% | Avoid CPU-only for Qwen4-35B |

## 4. Head-to-Head OpenAI API Benchmark: `llama.cpp` Vulkan vs. Strata SYCL UMA (`scripts/bench_openai_api.py`)

Model: **`Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf`** (`262,144` context, unique non-cached Rust prompts: `short-code` ~80 tok / 160 gen, `prompt-4k` ~16.5K actual tokens / 64 gen).

| Engine & Preset | KV Format | Speculative Drafting | `MemAvail` (Free RAM) | `short` `tg` (tok/s) | `16.5K` `pp` (tok/s) | `16.5K` TTFT | `16.5K` `tg` (tok/s) | % 1-tok Roofline (`16.5K`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Strata SYCL UMA` (`qwen4-256k`, default)** | **`q4_0` (100% resident)** | **In-file `blk.40` MTP (`--spec 3`, 75–84% acc)** | **`28.07 GiB`** | **`17.00`** | **`295.0`** | **`56.2s`** | **`15.50`** | **65.4%** (71.7% short) | **Best all-around: 1.77× faster prefill, +14.2 GiB free RAM, XMX active (`STRATA_PF_XMX=2`)** |
| `Strata SYCL UMA` (`qwen4-256k-int8`) | `int8` (100% resident) | In-file `blk.40` MTP (`--spec 3`, 77–89% acc) | `26.54 GiB` | **`17.30`** | **`316.5`** | **`51.4s`** | `7.30` | 30.8% | Peak prefill (`1.90×` vs Vulkan), but `int8` KV halves 16K decode BW |
| `Strata SYCL UMA` (`MTP=0`, suffix only) | `q4_0` (100% resident) | Suffix only (`--spec 2`) | `29.55 GiB` | `12.10` | `302.5` | `54.3s` | `4.80` | 20.3% | Confirms MTP adds +40.5% short / +223% at 16.5K |
| `Strata SYCL UMA` (`--kv-resident 20480`, `Unknown` gen) | `q4_0` (streamed) | In-file `blk.40` MTP (`--spec 3`, 74–78% acc) | `27.16 GiB` | `13.70` | `275.0` | `58.6s` | `6.80` | 28.7% | Pre-tuning: unnecessary KV streaming + missing `STRATA_INTEL_GEN=alchemist` |
| **`llama.cpp` Vulkan (`serve_thinkpad.sh qwen4-256k`)** | **`q8_0`** | **In-file `blk.40` MTP (`n_max=2`)** | `13.86 GiB` | **`17.70`** | `166.3` | `100.8s` | **`14.20`** | **59.9%** (74.7% short) | **Best `llama.cpp` preset: fast 2.2s short TTFT, lossless `q8_0` KV** |
| `llama.cpp` Vulkan (`serve_thinkpad.sh qwen4-dflash2`) | `q8_0` | External `DFlash2` (`n_max=3`) | `13.39 GiB` | `15.72` | `168.1` | `98.8s` | `10.19` | 43.0% | Slower than in-file `blk.40` MTP on both short and 16.5K |

## 5. Key ThinkPad Arc 140T (`8086:7d51`) Engineering Invariants Discovered

1. **All 10,240 experts fit in ONE 19.08 GiB UMA pool with zero mirror copy:** Strata `STRATA_UMA=1` + `--ple-io direct` keeps the `13.1 GiB` `Q5_0` PLE table on NVMe (`141K–148K rows/s`), leaving **`28.1 GiB` of free RAM** at 256K context (nearly double `llama.cpp`'s `13.9 GiB`).
2. **`STRATA_INTEL_GEN=alchemist` is required on Arrow Lake-H (`12.74.4`):** Strata's `intel_gpu_gen()` didn't list Arrow Lake's `intel_gpu_arl_h` ID and fell back to `Unknown`. Setting `STRATA_INTEL_GEN=alchemist` activates Arc 140T's Xe-LPG+ XMX hardware (`STRATA_PF_XMX=2`), boosting prefill to `295–316.5 tok/s` and decode to `15.5–17.3 tok/s`.
3. **Under `i915`, `SYCL_UR_USE_LEVEL_ZERO_V2=0` and `STRATA_FILL_SERIAL=1` are mandatory:** Level Zero V2 (`libur_adapter_level_zero_v2`) + pipelined fill caused intermittent `ExpertCache::verify_slot` zero-readback failures (`device 00000000`) and mid-run restarts under `i915` (with zero kernel GPU faults). Switching to Level Zero V1 + serial fill is 100% reliable (`0.95 GB/s`, 21.5 s fill).
4. **`STRATA_WINDOW_SYNC=1` is mandatory on Arc 140T (`7d51`):** Setting `STRATA_WINDOW_SYNC=0` caused an immediate crash/restart on the second request.
5. **Do NOT use `--kv-resident` KV streaming at 256K on 64 GB UMA:** With `25+ GiB` free RAM, keeping `q4_0` KV 100% resident (`1.41 GiB`) raises 16.5K decode from `6.8 tok/s` to **`15.5 tok/s`** (+128%).
6. **`GGML_VK_DISABLE_COOPMAT=1` is mandatory for `llama.cpp` Vulkan on Mesa `26.3.3` ANV:** Enabling `VK_KHR_cooperative_matrix` regresses `pp512` from `233.6` to `54.9 tok/s` (**4.3× slower**).
7. **Docker builds behind Mullvad VPN require `--network=host`:** Added to `scripts/build_strata_sycl.sh` so `apt-get` resolves DNS cleanly.
