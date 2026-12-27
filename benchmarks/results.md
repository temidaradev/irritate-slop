# Verified Hardware & Roofline Telemetry

Measured on **NixOS 27.05 (Linux 7.3.9)**, **Intel Arc B580** (`xe`, 16 GiB ReBAR, Mesa 26.3.2 ANV, `VK_KHR_cooperative_matrix`, **456 GB/s** GDDR6), **AMD Ryzen 7 7800X3D** (AVX-512 + VNNI + BF16), `llama.cpp` `b13735` (`fd36a77cf`).

## 1. CPU Memory Bandwidth & Latency (`benchmarks/mem_bw.c`)
Working set: **1024 MiB** pure AVX-512 read (>10× 96 MiB L3), **3 × 512 MiB** STREAM, **512 MiB** 128 B stride pointer-chase (2 MiB THP), physical cores `0–7` pinned first:

| Threads | Pure Read (GB/s) | Pure Read (GiB/s) | STREAM Copy (GB/s) | STREAM Triad (GB/s) | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `1` | 58.15 | 54.16 | — | — | Single core hits ~91% of GMI3 read link |
| `4` | 61.24 | 57.03 | — | — | Near GMI3 saturation |
| `6` | 61.04 | 56.85 | 46.05 | 49.89 | Physical cores only |
| `8` | **63.79** | **59.41** | **45.49** | **49.05** | **99.7%** of stock 2000 MHz FCLK (`64.0 GB/s`) GMI3 ceiling |
| `12` | 62.98 | 58.65 | — | — | SMT starts adding contention |
| `16` | 61.70 | 57.46 | 43.33 | 49.03 | SMT contention degrades Read & Copy |

- **Random DRAM latency:** **78.14–79.09 ns** (indicates probable AM5 `UCLK:MCLK = 1:2` divider at DDR5-6400; check BIOS `UCLK==MEMCLK` and FCLK 2133–2167 MHz).

## 2. Dense VRAM-Resident Roofline (`llama-bench`, `-dev Vulkan0 -ngl 999 -fa 1 -t 8`)

| Model (Active GPU Weights) | KV Quant | Depth | `pp512` (tok/s) | `tg128` (tok/s) | Theoretical Max (`456 / Active GB`) | % Roofline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-9B Q4_K_M** (`5.04 GB`) | `f16` | `d=0` | 2,173.34 ± 24.69 | 61.76 ± 0.76 | 90.4 tok/s | **68.3%** (~311 GB/s) |
| **Qwen3.5-9B Q4_K_M** (`5.04 GB`) | `f16` | `d=4096` | 1,660.93 ± 249.17 | 57.33 ± 0.28 | 90.4 tok/s | **63.4%** |
| **Qwen3.5-9B Q4_K_M** (`5.04 GB`) | **`q8_0`** | `d=0` | 2,087.50 ± 55.35 | 60.01 ± 1.54 | 90.4 tok/s | **66.4%** |
| **Qwen3.5-9B Q4_K_M** (`5.04 GB`) | **`q8_0`** | `d=4096` | **1,997.30** ± 24.39 | **58.88** ± 0.62 | 90.4 tok/s | **65.1%** (+20.3% `pp512`, +2.7% `tg128` vs `f16` at 4K!) |
| **Gemma-4-12B QAT-Q4_0** (`6.96 GB`) | `f16` | `d=0` | 1,797.81 ± 69.94 | 46.30 ± 1.59 | 65.5 tok/s | **70.7%** |
| **Gemma-4-12B QAT-Q4_0** (`6.96 GB`) | `f16` | `d=4096` | 1,079.39 ± 18.27 | 42.62 ± 0.15 | 65.5 tok/s | **65.1%** |
| **Gemma-4-12B QAT-Q4_0** (`6.96 GB`) | **`q8_0`** | `d=0` | 1,532.05 ± 241.45 | 46.68 ± 0.36 | 65.5 tok/s | **71.3%** (~325 GB/s) |
| **Gemma-4-12B QAT-Q4_0** (`6.96 GB`) | **`q8_0`** | `d=4096` | **1,191.50** ± 62.85 | **42.55** ± 0.15 | 65.5 tok/s | **65.0%** (+10.4% `pp512`, half KV VRAM vs `f16` at 4K!) |

## 3. Hybrid MoE Sweep: `Qwen4-35B-A3B-UD-Q4_K_XL` (`qwen4exp`, 33.74 GiB / 56.38B incl. PLE)

Tensor breakdown across 2 shards:
- **Per-Layer Embedding (`per_layer_token_embd`):** `10,987 MiB` (20.99B lookup-only params, stays on `CPU_Mapped` via `mmap` — not streamed).
- **Non-routed GPU (attention + shared FFN + output):** `2,324 MiB` (`2.44 GB`).
- **Routed experts (40 main layers × 256 experts, 8 active + `blk.40` MTP head `528 MiB`):** `20,400 MiB` (`blk.0–15` = `464 MiB/L` `Q4_K`, `blk.16–23` = `498 MiB/L`, `blk.24–39` = `562 MiB/L` `Q5_K`).
- **Active streamed bytes/tok (all CPU experts):** `2.44 GB` GPU + `0.668 GB` CPU (`8/256`) -> serialized ceiling `2.44/456 + 0.668/63.8 = 15.82 ms/tok` (**63.2 tok/s**).

| Split Strategy | GPU MoE Layers | `Vulkan0` Weights | Peak `llama.cpp` VRAM (~Total w/ Desktop) | `-t` | `pp512` (tok/s) | `tg128` (tok/s) | % Serialized Ceiling |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `-ncmoe 40` (all CPU) | 0 / 40 | 2,324 MiB | 2.84 GiB (~5.6 GiB) | 6 | 176.45 ± 18.95 | 32.17 ± 0.73 | 50.9% |
| `-ncmoe 40` (all CPU) | 0 / 40 | 2,324 MiB | 2.84 GiB (~5.6 GiB) | **8** | **196.76** ± 1.09 | **32.26** ± 0.09 | 51.0% |
| `-ncmoe 36` | 4 upper (`Q5_K`) | 4,572 MiB | 5.04 GiB (~7.8 GiB) | 8 | 210.52 ± 2.92 | 34.07 ± 0.27 | 50.8% |
| `-ncmoe 34` | 6 upper (`Q5_K`) | 5,696 MiB | 6.14 GiB (~8.9 GiB) | 8 | 221.23 ± 2.85 | 35.07 ± 0.46 | 50.8% |
| `-ncmoe 32` | 8 upper (`Q5_K`) | 6,820 MiB | 7.23 GiB (~10.0 GiB) | 8 | 235.57 ± 2.96 | 35.81 ± 0.57 | 50.2% |
| **`-ot` `blk.0..9`** | **10 lower (`Q4_K`)** | **6,964 MiB** | **7.37 GiB (~10.2 GiB)** | **8** | **282.16 ± 9.11** | **36.64 ± 0.03** | **51.1% (Best <=10.5 GiB sweet spot)** |
| `-ot` `blk.0..10` | 11 lower (`Q4_K`) | 7,428 MiB | 7.83 GiB (~10.6 GiB) | 8 | 285.71 ± 10.08 | 36.72 ± 0.19 | 50.4% |
| `-ot` `blk.0..11` | 12 lower (`Q4_K`) | 7,892 MiB | 8.28 GiB (~11.1 GiB) | 8 | 294.84 ± 10.71 | 37.61 ± 0.51 | 50.8% (lower-layer peak) |
| `-ot` `blk.0..12` | 13 lower (`Q4_K`) | 8,356 MiB | 8.73 GiB (~11.6 GiB) | 8 | 299.37 ± 13.84 | **36.60** ± 0.65 | Pressure inflection near 12 GiB |
| `-ncmoe 30` | 10 upper (`Q5_K`) | 7,944 MiB | 8.33 GiB (~11.1 GiB) | 8 | 249.77 ± 3.23 | 36.04 ± 0.93 | 48.9% |
| `-ncmoe 29` | 11 upper (`Q5_K`) | 8,506 MiB | 8.88 GiB (~11.7 GiB) | 8 | 258.86 ± 2.87 | **37.98** ± 0.15 | 50.7% (upper-layer peak) |
| `-ncmoe 28` | 12 upper (`Q5_K`) | 9,068 MiB | 9.43 GiB (**>12 GiB**) | 8 | 261.07 ± 1.55 | **37.49** ± 0.08 | Spillover drop (>9,329 MiB free) |

## 4. Live LAN Server Verification (`scripts/serve.sh`, `192.168.1.52:8080`)

| Preset | Context / Slots / KV | `llama-server` VRAM | Total GPU VRAM (Free) | Warm TTFT | Warm Decode (tok/s) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`qwen35-9b`** | `32768` / `-np 1` / `q8_0` | **4.87 GiB** (`4,984 MiB`) | **7.67 GiB** (`4,366 MiB` free) | **85.0 ms** | **61.23 tok/s** (67.7% roofline) | Dense VRAM-resident |
| **`gemma4-12b`** | `16384` / `-np 1` / `q8_0` | **6.31 GiB** (`6,463 MiB`) | **9.11 GiB** (`2,886 MiB` free) | **132.4 ms** | **46.57 tok/s** (71.1% roofline) | Dense VRAM-resident |
| **`qwen4-35b` (`MTP=off`)** | `32768` / `-np 1` / `q8_0` | **7.12 GiB** (`7,290 MiB`) | **9.92 GiB** (`2,063 MiB` free) | 442–847 ms | **30.0–31.1 tok/s** | 10 lower `Q4_K` layers on B580 |
| **`qwen4-35b` (`MTP=on`)** | `32768` / `-np 1` / `q8_0` | **7.28 GiB** (`7,451 MiB`) | **10.07 GiB** (`1,903 MiB` free) | 401–572 ms | **42.34** (code) / **46.36** (prose) | `--spec-type draft-mtp --spec-draft-n-max 2` (**64–75% draft acc, +36–55% tok/s!**) |
| **`qwen4-autolith` (`CPU_REPACK` + `4L` GPU)** | `262144` / `-np 1` / `q4_0` / `-ub 4096` | **7.61 GiB** | **10.44 GiB** (`1,524 MiB` free) | **608.6 tok/s** (`5.09s` / 3K tok) | **35.7–43 tok/s** (MTP) | **5.3× faster prefill vs `mmap` `-ub 512`**, `4.9 GiB` free RAM |
| **`qwen4-256k` (`CPU_REPACK` lossless KV)** | `262144` / `-np 1` / `q8_0` / `-ub 4096` | **7.61 GiB** | **10.44 GiB** (`1,528 MiB` free) | **549.7 tok/s** (`5.63s` / 3K tok) | **36.7 tok/s** (MTP) | **4.8× faster prefill**, lossless `q8_0` KV |
| **`qwen4-maxctx` (`CPU_REPACK` 512K)** | `524288` / `-np 1` / `q4_0` / `-ub 2048` | **7.69 GiB** | **10.48 GiB** (`1,478 MiB` free) | **381.4 tok/s** (`8.12s` / 3K tok) | **37.7 tok/s** (MTP) | **3.3× faster prefill**, 512K max fast context |
| *Old `qwen4` 640K (`mmap` `-ub 512`)* | *`655360` / `-np 1` / `q4_0` / `-ub 512`* | *7.31 GiB* | *10.13 GiB (`1,845 MiB` free)* | *114.6 tok/s (`187s` / 21.5K tok)* | *38.9–41.6 tok/s (MTP)* | *Superseded by `CPU_REPACK` + `-ub 4096` presets* |

## 5. RPC Smoke Test (`scripts/rpc-server.sh`)
- `ggml-rpc-server` on `127.0.0.1:50052` cleanly exposed `RPC0: 127.0.0.1:50052 (12216 MiB, 9290 MiB free)` to `llama-bench --rpc 127.0.0.1:50052 --list-devices`.

## 6. Strata SYCL (`bmg-g21` AOT, `q4_lite`) vs. `llama.cpp` Vulkan on `Qwen4-35B-A3B-UD-Q4_K_XL`

Built `Niko1221/Strata` `0.1.96` inside isolated Docker (`strata-sycl-dev`, Intel oneAPI `2026.2` / `ocloc 26.44.40734.8`, Level-Zero V2) with `AOT=bmg-g21 STRATA_GEOMETRY=q4_lite` (Xe2 `SG16` XMX prompt projections + fused INT8 ESIMD DPAS expert kernels).
Zero extra model downloads: prepared `pack-trunk40` (`773 MiB`), calibrated `qwen4_strp_ranks.bin` (`40×256`), and `mtp-rt-blk40` (`593 MiB`, native `Q5_K` + `--mtp-q4 proj`) directly from the existing `UD-Q4_K_XL` GGUF shards (`scripts/prepare_qwen4_strata.sh`).

### Hardware Physics & Roofline Probed by Strata
- **Arc B580 upstream PCIe link:** `16.0 GT/s × 8` (PCIe 4.0 x8) — probed **`13.8 GB/s`** host→device DMA.
- **NVMe direct PLE streaming (`--ple-io direct`):** probed **`105,212 rows/s`** — 10.7 GiB `per_layer_token_embd` stays on NVMe without bloating RAM.
- **7800X3D `CpuMoeMissPool` (8 physical cores, `VERIFY_NO_HOST=0`):** self-calibrated **`52.5–53.6 GB/s`** (`39–40 µs/expert`, **84% of our `63.8 GB/s` GMI3 roofline**) running concurrently with PCIe DMA (`pcie_frac = 0.10`) and B580 GDDR6 VRAM hits (`456 GB/s`).
- **KV streaming (`--kv-resident 20480`):** keeps only `20K` cells in B580 VRAM (`112 MiB` `q4_0` / `204 MiB` `int8`) while streaming `256K–655K` KV from pinned RAM (`90.5%–94.3%` VRAM block hit rate even at 66K tokens!), preserving `~3.6–4.2 GiB` (`1,845–2,149` experts) of B580 VRAM for hot experts at ALL context lengths.

### Measured OpenAI API Comparison (`scripts/bench_openai_api.py`, unique non-cached code prompts)

| Configuration | Context / KV | VRAM Cache (`Free`) | `GPUActive` (`MemAvail`) | `16.5K` Prompt | `66K` Prompt | Decode (`tg`) | VRAM Hit Rate | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *`llama.cpp` Vulkan (orig `mmap` `-ub 512`)* | `655K` / `q4_0` | `0L` MoE (`1,845 MiB`) | `~1 GiB` | `114.6 tok/s` (`21.5K` in `187s`) | — | `34.6–45.8 tok/s` | `0%` | Slow mmap prefill |
| *`llama.cpp` Vulkan (`qwen4-autolith` tuned)* | `256K` / `q4_0` | `4L` static (`1,524 MiB`) | `20.8 GiB` (`3.5 GiB`) | `495.9 tok/s` (`21.5K` in `43.3s`) | — | `35.5–52.6 tok/s` | `10%` | 4.3× faster than orig |
| *`llama.cpp` Vulkan (`qwen4-maxctx` tuned)* | `512K` / `q4_0` | `0L` static (`1,478 MiB`) | `20.8 GiB` | `381.4 tok/s` (`3K`) | — | `37.7 tok/s` | `0%` | KV fills VRAM at >512K |
| Strata SYCL (`NO_HOST=1`, no MTP) | `256K` / `int8` | `2,308` / `4.49 GiB` (`1,720 MiB`) | `18.5 GiB` (`5.3 GiB`) | `1,690.7 tok/s` (`10.1s`) | `2,093.2 tok/s` (`32.1s`) | `17.0–17.4 tok/s` | `~22%` | PCIe-only misses (`13.8 GB/s`) |
| Strata SYCL (`NO_HOST=1`, MTP `--spec 3`) | `256K` / `int8` | `2,060` / `4.00 GiB` (`1,232 MiB`) | `19.4 GiB` (`3.4 GiB`) | `1,750.0 tok/s` (`9.45s`) | `1,986.8 tok/s` (`33.7s`) | `19.0–21.3 tok/s` | `~20%` | PCIe-only misses (T=4 `134 ms`) |
| **Strata `qwen4-256k-int8`** (`NO_HOST=0`, `--adapt-every 0`) | `256K` / `int8` | `2,085` / `4.07 GiB` (`1,199 MiB`) | `18.9 GiB` (`3.7 GiB`) | **`1,763.5 tok/s` (`9.44s`)** | **`2,099.7 tok/s` (`31.5s`)** | `20.6–25.0 tok/s` | `25.2–30.3%` | **Peak prefill (4.2× vs tuned `llama.cpp`, 18.3× vs orig)** |
| **Strata `qwen4-256k`** (`NO_HOST=0`, 100% mirror + `--adapt-every 4`) | `256K` / `q4_0` | `2,149` / `4.19 GiB` (`1,262 MiB`) | `21.8 GiB` (`1.0–1.3 GiB`) | **`1,309.3 tok/s` (`12.7s`)** | **`1,393.0 tok/s` (`46.6s`)** | **`31.3–38.1 tok/s`** | **`61.9→76.6%`!** | **Best all-around: 76.6% VRAM hits, `38.1 tok/s` @ 65K!** |
| **Strata `qwen4-655k`** (`NO_HOST=0`, `--adapt-every 0`) | **`655K`** / `q4_0` | `1,845` / `3.60 GiB` (`1,284 MiB`) | `19.6 GiB` (`3.6–4.2 GiB`) | **`1,247.8 tok/s` (`13.3s`)** | **`1,341.8 tok/s` (`49.3s`)** | **`23.5–27.5 tok/s`** | `23.6–28.7%` | **Full 655K ctx w/ 3.6 GiB VRAM experts + 3.5× prefill vs `llama.cpp` maxctx** |

### Key Systems Invariants Discovered
1. **`STRATA_VERIFY_NO_HOST=0` is NaN-free on Linux `7.3.9` + Compute Runtime `26.44`** (`STRATA_DBG_NAN=1` verified `0 non-finite` across residuals, PLE, and GDN states) and unlocks 7800X3D AVX-512 `CpuMoeMissPool` (`53.6 GB/s` vs `13.8 GB/s` PCIe alone).
2. **Adaptive eviction without 100% mirroring kills prefill (`183.7 tok/s`):** Evicting unmirrored VRAM experts forces synchronous SSD reads on subsequent prefill chunks. Pairing `--adapt-every 4` with `STRATA_LEND_MIRROR=3000` (100% expert mirror = `19.92 GiB`) keeps BOTH **`1,393 tok/s` prefill AND `76.6%` VRAM hit rate (`38.1 tok/s` decode)**.
3. **30 GiB RAM pinned-USM safety boundary (`<= 21.8 GiB` `GPUActive`):** Forcing `STRATA_MIRROR_MIB=20600` past physical `MemFree` (`22.98 GiB` `GPUActive` with `256K int8` KV) caused Linux swap stalls and `xe` GPU page faults (`Fault response: Unsuccessful -ENOENT` -> `UR_RESULT_ERROR_DEVICE_LOST`). `scripts/serve_strata.sh` leaves `STRATA_MIRROR_MIB` automatic and checks `/proc/meminfo` `MemAvailable >= 24 GiB` before enabling the 100% adaptive mirror.
4. **NixOS bash `compgen -e` quirk:** Minimal non-interactive bash lacked `progcomp`, silently dropping `STRATA_*` env overrides in upstream-style wrappers; `scripts/strata-sycl-exec.sh` uses `env -0` instead.
