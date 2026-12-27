#!/usr/bin/env bash
set -euo pipefail

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="${LAB_DIR}/llama.cpp/build/bin/llama-bench"

python3 - <<'PY' > /tmp/prompt3k.json
import json
chunk = """pub async fn forward_request(client: &reqwest::Client, url: &str, body: Vec<u8>) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let resp = client.post(url).header("content-type", "application/json").body(body).send().await?;
    let status = resp.status();
    let bytes = resp.bytes().await?.to_vec();
    if !status.is_success() { return Err(format!("upstream error: {status}").into()); }
    Ok(bytes)
}
"""
text = "Analyze this Rust codebase excerpt and summarize the error handling pattern concisely:\n\n" + (chunk * 26)
print(json.dumps({
    "messages": [{"role": "user", "content": text}],
    "max_tokens": 128,
    "reasoning_effort": "off"
}))
PY

trap 'rm -f /tmp/prompt3k.json /tmp/verify_preset.log' EXIT

verify_preset() {
  local preset="$1"
  echo ""
  echo "=== VERIFY PRESET: ${preset} ==="
  PORT=8089 "${LAB_DIR}/scripts/serve.sh" "${preset}" > /tmp/verify_preset.log 2>&1 &
  local pid=$!
  local ok=0
  for _ in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8089/health >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "${pid}" 2>/dev/null; then break; fi
    sleep 0.5
  done
  if [[ "${ok}" -eq 1 ]]; then
    echo -n "VRAM loaded: "
    "${BENCH}" --list-devices 2>&1 | grep Vulkan0
    free -h | awk 'NR==2 || NR==3'
    curl -sf http://127.0.0.1:8089/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"ok"}],"max_tokens":8,"reasoning_effort":"off"}' >/dev/null
    echo -n "3K Prompt + 128 Gen: "
    curl -sf http://127.0.0.1:8089/v1/chat/completions -H "Content-Type: application/json" \
      -d @/tmp/prompt3k.json \
      | jq -c '{prompt_n: .timings.prompt_n, prompt_s: ((.timings.prompt_ms/1000)*100|round/100), pp_tps: (.timings.prompt_per_second*10|round/10), tg_tps: (.timings.predicted_per_second*10|round/10), tok: .usage.completion_tokens, draft_acc: .timings.draft_n_accepted, draft_n: .timings.draft_n}'
  else
    echo "FAILED:"
    tail -n 20 /tmp/verify_preset.log
  fi
  kill "${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
}

verify_preset qwen4-autolith
verify_preset qwen4-256k
