# Multi-Machine AI Inference Lab (Arc B580 Desktop + Arc 140T 64 GB ThinkPad)

Version-controlled inference lab for NixOS keeping Mesa ANV Vulkan native on the host and Intel oneAPI SYCL / vLLM XPU isolated in Docker across both the **Arc B580 desktop** (`32 GB` RAM, `bmg-g21` AOT) and **ThinkPad E16 Gen 3** (`Core Ultra 7 255H + Arc 140T + 64 GB` DDR5-5600 UMA, SPIR-V JIT).

## Repository Layout
- `flake.nix` — Reproducible Nix devShell (`cmake`, `ninja`, `shaderc`, `vulkan-headers`, `vulkan-loader`, `curl`, `python3` + Strata deps `numpy`/`regex`/`jinja2`/`pillow`/`psutil`/`zstandard`, `jq`) with `NIX_ENFORCE_NO_NATIVE` unset so `-march=native` compiles full native CPU ISA (AVX-512 on 7800X3D, AVX2 + AVX_VNNI on Core Ultra 7 255H).
- `benchmarks/mem_bw.c` — Standalone hybrid-aware (`P -> E -> LPE`, physical-first) AVX-512 / AVX2 DRAM read, STREAM Copy/Triad, and 512 MiB pointer-chase DRAM latency benchmark.
- `benchmarks/results.md` — Desktop Arc B580 + 7800X3D roofline, `llama.cpp` Vulkan, and Strata SYCL `bmg-g21` AOT benchmarks.
- `benchmarks/results-thinkpad.md` — ThinkPad Core Ultra 7 255H + Arc 140T 64 GB UMA roofline (`80.57 GB/s`), `llama.cpp` Vulkan, and Strata SYCL UMA benchmarks (`Qwen4-35B-A3B-Uncensored-AD-Q4_K_M`).
- `scripts/serve.sh` — Reproducible desktop LAN `llama-server` launcher (`qwen35-9b`, `gemma4-12b`, `qwen4-autolith`, `qwen4-256k`, `qwen4-maxctx`, `qwen4-35b`) with Flash Attention, physical core pinning (`0-7`), and Prometheus `/metrics`.
- `scripts/serve_thinkpad.sh` — ThinkPad Arc 140T Vulkan UMA `llama-server` launcher (`qwen4-256k` w/ in-file `blk.40` MTP, `qwen4-dflash2`, `qwen4-512k`, `flint-256k`) with `GGML_VK_DISABLE_COOPMAT=1` and P-core pinning (`0-5`).
- `scripts/prepare_qwen4_strata.sh` — Zero-download converter preparing `pack-trunk40`, calibrated `qwen4_strp_ranks.bin`, and native `blk.40` MTP drafter (`mtp-rt-blk40`) from existing single-file or multi-shard Qwen4 GGUFs.
- `scripts/build_strata_sycl.sh` — Builds the isolated `strata-sycl-dev` Docker image (Intel oneAPI + Level Zero, `--network=host`) and auto-selects `AOT=bmg-g21` (desktop B580) or SPIR-V JIT `I8_ESIMD=OFF` (ThinkPad Arc 140T `8086:7d51`).
- `scripts/strata-sycl-exec.sh`, `scripts/serve_strata.sh` & `scripts/serve_strata_thinkpad.sh` — Non-root Docker runner and OpenAI + Anthropic server launchers for Strata SYCL (desktop B580 KV-streaming presets and ThinkPad 64 GB UMA single-pool resident presets).
- `scripts/bench_openai_api.py` — Apples-to-apples OpenAI API prompt/decode/RAM/GPUActive benchmark script.
- `scripts/verify_all.sh` — End-to-end verification suite covering `$ORIGIN` `RUNPATH`, `mem_bw.c`, context/KV sweeps, live LAN presets, and RPC enumeration.
- `scripts/sweep_moe.sh` — Hybrid 30B–35B MoE tuning sweep (`-t 6` vs `-t 8`, `--n-cpu-moe` descent tracking B580 VRAM <= 10.5 GiB).
- `scripts/rpc-server.sh` — Optional `ggml-rpc-server` template (TCP `50052`) for heterogeneous sharding with the MacBook M4 Pro.
- `autolith/init.lisp` — Autolith local OpenAI-compatible provider registering `qwen4-35b-a3b` (256K), `qwen4-35b-a3b-655k` (655K), `qwen3.5-9b`, and `gemma-4-12b`.
- `autolith/init-lab-template.lisp` — Multi-machine Autolith template routing across `desktop-b580`, `thinkpad-64gb`, and `macbook-m4pro`.
- `handoffs/thinkpad-255h-64gb.md` & `handoffs/macbook-m4pro-24gb.md` — Hardware-specific Antigravity agent handoff specs for setting up the 64 GB ThinkPad (Core Ultra 7 255H / Arc 140T UMA) and 24 GB MacBook Pro (M4 Pro Metal).
- `systemd/llama-server.service` — User systemd unit for persistent LAN serving.
- `containers/docker-compose.yml` & `containers/README.md` — Isolated `llama.cpp` SYCL (`GGML_SYCL_BMG_VRAM_CHECK=1`) and `vllm/vllm-openai-xpu` templates.
- `nixos/host-recommendations.nix` — Declarative NixOS firewall (`8080`), `render`/`video` groups, and optional `xe` `preempt_timeout_us` snippet.

## Quick Commands
```bash
# --- Strata SYCL (Battlemage bmg-g21 AOT, fastest Qwen4 prefill + 655K streamed KV) ---
git clone --depth 1 https://github.com/Niko1221/Strata.git Strata
nix develop --command ./scripts/prepare_qwen4_strata.sh
./scripts/build_strata_sycl.sh

# Launch Strata SYCL OpenAI + Anthropic server on http://0.0.0.0:8080
./scripts/serve_strata.sh qwen4-256k      # Best all-around: 256K q4_0, live adaptive VRAM cache (76.6% hits, 31-38 tok/s tg, ~1,393 tok/s pp)
./scripts/serve_strata.sh qwen4-256k-int8 # Peak prefill: 256K int8 KV (~2,100 tok/s pp, 21-25 tok/s tg, 3.7 GiB free RAM)
./scripts/serve_strata.sh qwen4-655k      # Full 655K Autolith ctx: 20K resident VRAM KV + 3.6 GiB VRAM experts (~1,342 tok/s pp, 24-28 tok/s tg)

# Connect Autolith (works with both serve_strata.sh and serve.sh on port 8080)
AUTOLITH_LLAMA_KEY=local autolith --model local-llama/qwen4-35b-a3b       # 256K preset
AUTOLITH_LLAMA_KEY=local autolith --model local-llama/qwen4-35b-a3b-655k  # 655K preset

# --- ThinkPad 64 GB UMA (Core Ultra 7 255H + Arc 140T 8086:7d51, Qwen4-35B-A3B-Uncensored-AD-Q4_K_M) ---
./scripts/serve_strata_thinkpad.sh qwen4-256k      # Best all-around: 100% UMA resident, 295 tok/s pp, 15.5-17.0 tok/s tg, 28 GiB free RAM
./scripts/serve_strata_thinkpad.sh qwen4-256k-int8 # Peak prefill (316.5 tok/s pp, 17.3 tok/s short tg)
./scripts/serve_thinkpad.sh qwen4-256k             # llama.cpp Vulkan + in-file blk.40 MTP (17.7 tok/s short, 14.2 tok/s @ 16.5K, 2.2s TTFT)
./scripts/serve_thinkpad.sh flint-256k             # Flint v1.1 (39.8B-A2.5B) 256K Vulkan UMA
AUTOLITH_LLAMA_KEY=local autolith --model thinkpad-64gb/qwen4-35b-a3b-uncensored

# --- llama.cpp (Host Mesa ANV Vulkan + native AVX-512 + RPC) ---
nix develop --command bash -c '
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git llama.cpp
  cmake -S llama.cpp -B llama.cpp/build -G Ninja \
    -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_RPC=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DCMAKE_BUILD_RPATH="\$ORIGIN" -DCMAKE_BUILD_TYPE=Release
  cmake --build llama.cpp/build --config Release -j 8
'

# Start llama.cpp LAN server presets on http://0.0.0.0:8080
./scripts/serve.sh qwen35-9b      # 9B dense VRAM-resident (~61 tok/s, 7.7 GiB total VRAM)
./scripts/serve.sh gemma4-12b     # 12B dense VRAM-resident (~47 tok/s, 9.1 GiB total VRAM)
./scripts/serve.sh qwen4-autolith # 35B-A3B 256K Autolith (CPU_REPACK + 4L GPU + ub=4096: ~496-609 tok/s pp, ~36-52 tok/s tg)
./scripts/serve.sh qwen4-256k     # 35B-A3B 256K lossless q8_0 KV (CPU_REPACK + ub=4096: ~550 tok/s pp, ~37 tok/s tg)
./scripts/serve.sh qwen4-maxctx   # 35B-A3B 512K max fast context (CPU_REPACK + ub=2048: ~381 tok/s pp, ~38 tok/s tg)
./scripts/serve.sh qwen4-35b      # 35B-A3B 32K fast hybrid (8L GPU + CPU_REPACK + q8_0 + MTP)

# Test OpenAI chat completion & Prometheus metrics
curl -s http://192.168.1.52:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-9b","messages":[{"role":"user","content":"Say ok."}],"max_tokens":16}' | jq .
curl -s http://192.168.1.52:8080/metrics | grep -E 'llamacpp:(prompt|predicted)_tokens'

# Install as a systemd user service
mkdir -p ~/.config/systemd/user
ln -sf /home/temidaradev/Projects/irritate-slop/systemd/llama-server.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now llama-server.service

# Run Hybrid MoE sweep later (example: 48-layer 30B-A3B)
./scripts/sweep_moe.sh /path/to/model.gguf 48
```
