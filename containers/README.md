# Isolated Intel XPU / SYCL Containers (Arc B580)

These templates keep Intel oneAPI / Level Zero / SYCL and vLLM XPU runtimes completely off the NixOS host while exposing the Arc B580 (`/dev/dri`) cleanly inside Docker.

## Hardware-Specific Guardrails Configured Here
- **`devices: ["/dev/dri:/dev/dri"]` + `group_add: ["26", "303"]`**: Maps the host `video` (`26`) and `render` (`303`) groups into the container for direct `xe` / Level Zero access.
- **`ipc: host` + `shm_size: 8gb`**: Prevents shared-memory exhaustion during SYCL graph compilation and vLLM worker IPC.
- **`GGML_SYCL_BMG_VRAM_CHECK=1`**: Enforces Battlemage VRAM headroom checks so `llama.cpp` SYCL fails loudly instead of silently spilling allocations across PCIe into system RAM.
- **`ZES_ENABLE_SYSMAN=1`**: Enables Intel Level Zero Sysman telemetry (free/used VRAM reporting) inside containers.
- **`SYCL_CACHE_PERSISTENT=1`**: Persists compiled SYCL/SPIR-V kernels in the `sycl-kernel-cache` Docker volume across runs.

## Usage (Phase 6 — Pulls Images Only When Run)

### 1. Compare `llama.cpp` SYCL vs. Native Host Vulkan (`llama-bench`)
```bash
cd /home/temidaradev/Projects/irritate-slop/containers
docker compose --profile sycl-bench run --rm llama-sycl-bench
```

Override the GGUF path cleanly:
```bash
BENCH_MODEL=/lmstudio-models/lmstudio-community/gemma-4-12B-it-QAT-GGUF/gemma-4-12B-it-QAT-Q4_0.gguf \
  docker compose --profile sycl-bench run --rm llama-sycl-bench
```

### 2. Run `llama.cpp` SYCL OpenAI-Compatible Server (Port 8081)
```bash
docker compose --profile sycl-server up llama-sycl-server
```

### 3. Run `vllm/vllm-openai-xpu` (Port 8000)
```bash
VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct docker compose --profile vllm-xpu up vllm-xpu
```
*(Adjust `--gpu-memory-utilization` down if the desktop session is holding >2 GiB of B580 VRAM.)*
