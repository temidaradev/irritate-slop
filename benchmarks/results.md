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

## 3. Live LAN Server Verification (`scripts/serve.sh`, `192.168.1.52:8080`)

| Preset | Context / Slots / KV | `llama-server` VRAM | Total GPU VRAM (Free) | Warm TTFT | Warm Decode (tok/s) | `/v1/models` & `/metrics` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen35-9b`** | `32768` / `-np 1` / `q8_0` | **4.87 GiB** (`4,984 MiB`) | **7.67 GiB** (`4,366 MiB` free) | **85.0 ms** | **61.23 tok/s** (67.7% roofline) | PASS |
| **`gemma4-12b`** | `16384` / `-np 1` / `q8_0` | **6.31 GiB** (`6,463 MiB`) | **9.11 GiB** (`2,886 MiB` free) | **132.4 ms** | **46.57 tok/s** (71.1% roofline) | PASS |

## 4. RPC Smoke Test (`scripts/rpc-server.sh`)
- `ggml-rpc-server` on `127.0.0.1:50052` cleanly exposed `RPC0: 127.0.0.1:50052 (12216 MiB, 9290 MiB free)` to `llama-bench --rpc 127.0.0.1:50052 --list-devices`.
