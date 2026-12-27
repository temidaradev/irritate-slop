# Desktop AI Inference Lab (Arc B580 + Ryzen 7 7800X3D)

Version-controlled inference lab for NixOS keeping Mesa ANV Vulkan native on the host and Intel oneAPI SYCL / vLLM XPU isolated in Docker.

## Repository Layout
- `flake.nix` — Reproducible Nix devShell (`cmake`, `ninja`, `shaderc`, `vulkan-headers`, `vulkan-loader`, `curl`, `python3`, `jq`) with `NIX_ENFORCE_NO_NATIVE` unset so `-march=native` compiles full AVX-512 + VNNI + BF16.
- `benchmarks/mem_bw.c` — Standalone physical-core-pinned AVX-512 DRAM read, STREAM Copy/Triad, and 512 MiB pointer-chase DRAM latency benchmark.
- `benchmarks/results.md` — Recorded hardware roofline, context-depth (`d=0` vs `d=4096`), KV quant (`f16` vs `q8_0`), and live LAN server telemetry.
- `scripts/serve.sh` — Reproducible LAN `llama-server` launcher (`qwen35-9b`, `gemma4-12b`, or `moe` presets) with Flash Attention, `q8_0` KV cache, physical core pinning (`0-7`), and Prometheus `/metrics`.
- `scripts/verify_all.sh` — End-to-end verification suite covering `$ORIGIN` `RUNPATH`, `mem_bw.c`, context/KV sweeps, live LAN presets, and RPC enumeration.
- `scripts/sweep_moe.sh` — Hybrid 30B–35B MoE tuning sweep (`-t 6` vs `-t 8`, `--n-cpu-moe` descent tracking B580 VRAM <= 10.5 GiB).
- `scripts/rpc-server.sh` — Optional `ggml-rpc-server` template (TCP `50052`) for heterogeneous sharding with the MacBook M4 Pro.
- `systemd/llama-server.service` — User systemd unit for persistent LAN serving.
- `containers/docker-compose.yml` & `containers/README.md` — Isolated `llama.cpp` SYCL (`GGML_SYCL_BMG_VRAM_CHECK=1`) and `vllm/vllm-openai-xpu` templates.
- `nixos/host-recommendations.nix` — Declarative NixOS firewall (`8080`) and `render`/`video` group snippet.

## Quick Commands
```bash
# Build llama.cpp (Vulkan + native AVX-512 + RPC, relocatable $ORIGIN RUNPATH)
nix develop --command bash -c '
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git llama.cpp
  cmake -S llama.cpp -B llama.cpp/build -G Ninja \
    -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_RPC=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DCMAKE_BUILD_RPATH="\$ORIGIN" -DCMAKE_BUILD_TYPE=Release
  cmake --build llama.cpp/build --config Release -j 8
'

# Start LAN server presets on http://0.0.0.0:8080
./scripts/serve.sh qwen35-9b      # 9B dense VRAM-resident (~61 tok/s, 7.7 GiB total VRAM)
./scripts/serve.sh gemma4-12b     # 12B dense VRAM-resident (~47 tok/s, 9.1 GiB total VRAM)
./scripts/serve.sh qwen4-autolith # 35B-A3B 256K Autolith (CPU_REPACK + 4L GPU + ub=4096: ~609 tok/s pp, ~36-43 tok/s tg)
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
