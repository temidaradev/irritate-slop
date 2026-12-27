#!/usr/bin/env python3
"""Head-to-head OpenAI-compatible API benchmark (works on both llama-server & Strata).
Measures prompt processing (short, 4K, 16K), decode tok/s, TTFT, and host RAM/GPUActive.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import uuid


def read_meminfo() -> dict[str, float]:
    out = {}
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            k, rest = line.split(":", 1)
            val_kb = int(rest.strip().split()[0])
            out[k] = val_kb / 1024.0  # MiB
    return {
        "mem_avail_gib": out.get("MemAvailable", 0.0) / 1024.0,
        "gpu_active_gib": out.get("GPUActive", 0.0) / 1024.0,
        "swap_used_gib": (out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0)) / 1024.0,
    }


def make_code_prompt(approx_tokens: int) -> str:
    """Generate a unique non-cacheable Rust/systems code prompt of ~approx_tokens."""
    nonce = uuid.uuid4().hex[:12]
    chunks = [f"// Benchmark run {nonce}\n"]
    # ~24 tokens per snippet block
    n_blocks = max(1, approx_tokens // 26)
    for i in range(n_blocks):
        chunks.append(
            f"pub fn layer_{i:04d}_{nonce}(x: &[f32; 64], scale: f32) -> f32 {{\n"
            f"    let mut acc = {(i % 17) + 1}.0f32 * scale;\n"
            f"    for k in 0..64 {{ acc += x[k] * ((k + {i}) as f32 * 0.015625); }}\n"
            f"    acc.tanh()\n"
            f"}}\n"
        )
    chunks.append(
        "\nSummarize the numerical behavior of the functions above in 4 concise bullet points, "
        "then write a 15-line Rust unit test checking layer_0000.\n"
    )
    return "".join(chunks)


def run_case(url: str, model: str, label: str, prompt: str, max_tokens: int, think: bool) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    timings = None
    usage = None
    chunks = 0
    text_parts = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    text_parts.append(piece)
    elapsed = time.perf_counter() - t0
    mem = read_meminfo()

    prompt_n = (timings or {}).get("prompt_n") or (usage or {}).get("prompt_tokens") or 0
    pred_n = (timings or {}).get("predicted_n") or (usage or {}).get("completion_tokens") or chunks
    pp_tps = (timings or {}).get("prompt_per_second")
    tg_tps = (timings or {}).get("predicted_per_second")
    if pp_tps is None and ttft and prompt_n:
        pp_tps = prompt_n / ttft
    if tg_tps is None and ttft is not None and elapsed > ttft and pred_n > 1:
        tg_tps = (pred_n - 1) / (elapsed - ttft)

    rec = {
        "label": label,
        "prompt_tokens": prompt_n,
        "gen_tokens": pred_n,
        "ttft_s": round(ttft or elapsed, 3),
        "total_s": round(elapsed, 3),
        "pp_tps": round(pp_tps or 0.0, 2),
        "tg_tps": round(tg_tps or 0.0, 2),
        "mem_avail_gib": round(mem["mem_avail_gib"], 2),
        "gpu_active_gib": round(mem["gpu_active_gib"], 2),
        "swap_used_gib": round(mem["swap_used_gib"], 2),
        "sample": "".join(text_parts)[:120].replace("\n", " "),
    }
    print(
        f"[{label:12s}] prompt={rec['prompt_tokens']:5d} tok | pp={rec['pp_tps']:7.1f} tok/s | "
        f"TTFT={rec['ttft_s']:5.2f}s | gen={rec['gen_tokens']:3d} tok | tg={rec['tg_tps']:6.2f} tok/s | "
        f"MemAvail={rec['mem_avail_gib']:5.2f}G GPUActive={rec['gpu_active_gib']:5.2f}G Swap={rec['swap_used_gib']:4.2f}G",
        flush=True,
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--think", action="store_true", help="enable thinking mode")
    ap.add_argument("--sizes", default="short,4k,16k", help="comma-separated: short,4k,16k,22k")
    a = ap.parse_args()

    results = []
    for name in [s.strip() for s in a.sizes.split(",") if s.strip()]:
        if name == "short":
            prompt = (
                f"Run {uuid.uuid4().hex[:8]}: Write a clean, idiomatic Rust function implementing "
                "a lock-free ring buffer single-producer single-consumer queue with power-of-two capacity, "
                "using std::sync::atomic::Ordering::Acquire/Release correctly, plus a short explanation."
            )
            results.append(run_case(a.url, a.model, "short-code", prompt, 160, a.think))
        elif name == "4k":
            results.append(run_case(a.url, a.model, "prompt-4k", make_code_prompt(4000), 64, a.think))
        elif name == "16k":
            results.append(run_case(a.url, a.model, "prompt-16k", make_code_prompt(16000), 64, a.think))
        elif name == "22k":
            results.append(run_case(a.url, a.model, "prompt-22k", make_code_prompt(22000), 64, a.think))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
