# cspeed-metal Service & OpenAI API Operations Guide

**cspeed-metal** runs a standalone Pure Metal 4 C++20 inference server (`Inkling-2-Mini` Basalt Superblock v2 + Native DFlash2 + Basalt N-gram + INT8/NVFP4 KV cache) exposing a standard **OpenAI-compatible REST & SSE Streaming API** for local apps, agents, IDEs, and scripts on Apple Silicon.

Base installation path:
```bash
export CSPEED_DIR="$HOME/Desktop/local_model_exps/cspeed-metal"
```

---

## 1. Starting, Stopping, and Monitoring the Service

### Background Service (Recommended for Other Applications)
Use `service.sh` to run the server in the background with PID tracking, automatic `/health` readiness waiting, and log capture (`$CSPEED_DIR/run/cspeed-metal.log`):

```bash
# Start in the background (default: http://127.0.0.1:8000/v1)
"$CSPEED_DIR/service.sh" start

# Check health, loaded pack, KV memory, and live throughput metrics
"$CSPEED_DIR/service.sh" status

# Follow live server logs
"$CSPEED_DIR/service.sh" logs

# Restart (e.g. after changing PORT, KV_FORMAT, or MAX_CONTEXT)
"$CSPEED_DIR/service.sh" restart

# Stop cleanly
"$CSPEED_DIR/service.sh" stop
```

### Foreground Mode (Interactive Terminal / Debugging)
```bash
"$CSPEED_DIR/serve.sh"
# Press Ctrl+C to stop cleanly
```

### Configuration Profiles (Environment Variables)
Pass any environment variable before `service.sh start` or `serve.sh`:

| Variable | Default | Options / Notes |
|---|---|---|
| `HOST` | `127.0.0.1` | Use `0.0.0.0` to expose on LAN |
| `PORT` | `8000` | Any free TCP port |
| `MODEL_ALIAS` | `inkling2-mini` | Primary alias returned by `/v1/models` |
| `PACK` | `q4e3-v2` | `q4e3-v2` (11.09 GiB lossless 3-bit MoE, fastest), `q4e2` (8.24 GiB ultra-compact), or path |
| `KV_FORMAT` | `int8` | `int8` (default, 2× smaller, `cos=0.99997`), `nvfp4` (64K ctx in `0.78 GiB`), `fp16` |
| `MAX_CONTEXT` | `16384` | Sequence length (`16384` ≈ 424 MiB `int8`; `65536` ≈ 0.78 GiB `nvfp4`) |
| `DFLASH2` | `true` | `true` / `false` — Native Metal 4 5-layer speculative drafter (`~46–60 tok/s`) |
| `NGRAM` | `true` | `true` / `false` — Basalt zero-compute N-gram prompt-lookup drafter |
| `VERIFY_K` | `4` | Speculative tokens verified per step (`1..7`) |
| `API_KEY` | *(empty)* | Set a secret string to require `Authorization: Bearer <API_KEY>` |

#### Common Presets
```bash
# Default balanced high-speed mode (16K INT8 KV, ~424 MiB KV RAM, 45–60 tok/s)
"$CSPEED_DIR/service.sh" start

# Ultra-long 64K context mode (0.78 GiB NVFP4 KV RAM on 24 GiB MacBook Pro!)
KV_FORMAT=nvfp4 MAX_CONTEXT=65536 "$CSPEED_DIR/service.sh" restart

# Low-RAM compact mode (8.24 GiB 2-bit MoE pack)
PACK=q4e2 KV_FORMAT=nvfp4 MAX_CONTEXT=32768 "$CSPEED_DIR/service.sh" restart

# LAN-accessible with Bearer API Key auth
HOST=0.0.0.0 PORT=8000 API_KEY="my-secret-key" "$CSPEED_DIR/service.sh" restart
```

---

## 2. API Reference

Default Base URL: **`http://127.0.0.1:8000/v1`**

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Readiness probe, device info, loaded pack, KV format & MiB, load time |
| `GET` | `/metrics` | Cumulative requests, prompt cache hit %, generated tokens, avg tok/s, spec acceptance %, N-gram hits |
| `GET` | `/v1/models` | Lists available model aliases (`inkling2-mini`, `cogitx-slm-moe`, `inkling2-mini-metal`, `inkling2-mini-m5-q4e3-v2`) |
| `POST` | `/v1/chat/completions` | Chat completions (streaming SSE & non-streaming, `reasoning_effort`, `reasoning_content`, prefix cache) |
| `POST` | `/v1/completions` | Raw text completions (streaming SSE & non-streaming) |

### Key Request Parameters (`/v1/chat/completions`)
- `model`: `"inkling2-mini"` (or `"cogitx-slm-moe"`)
- `messages`: standard OpenAI `[{"role": "system"|"user"|"assistant", "content": "..."}]`
- `stream`: `true` (Server-Sent Events) or `false`
- `stream_options`: `{"include_usage": true}` to receive final `usage`, `cached_tokens`, and `timings` chunk
- `max_tokens` / `max_completion_tokens`: defaults to `2048`
- `temperature`: `0.0` (greedy + Native DFlash2 + Basalt N-gram fastest path!) or `> 0.0` (`top_p`, `top_k`, `min_p`, `seed` sampling)
- `stop`: string or list of stop strings
- `reasoning_effort`:
  - `"none"` — skips thinking completely and streams `delta.content` from token 1 (best for coding, low latency, and 100% multi-turn KV cache hits!)
  - `"minimal"` / `"low"` / `"medium"` (default) / `"high"` — streams internal reasoning in `delta.reasoning_content` and the final answer in `delta.content`

---

## 3. Integrating with Other Applications

### A. Python (`openai` SDK — Streaming & Multi-Turn)
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local",  # or your API_KEY if set
)

stream = client.chat.completions.create(
    model="inkling2-mini",
    messages=[
        {"role": "system", "content": "You are a concise software engineer."},
        {"role": "user", "content": "Write a thread-safe LRU cache in Python."},
    ],
    max_tokens=512,
    temperature=0.0,
    stream=True,
    stream_options={"include_usage": True},
    extra_body={"reasoning_effort": "none"},  # or "medium" for reasoning_content
)

for chunk in stream:
    if chunk.choices:
        delta = chunk.choices[0].delta
        rc = getattr(delta, "reasoning_content", None)
        if rc:
            print(rc, end="", flush=True)
        if delta.content:
            print(delta.content, end="", flush=True)
```

### B. Node.js / TypeScript (`openai` npm package)
```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8000/v1",
  apiKey: "local",
});

const stream = await client.chat.completions.create({
  model: "inkling2-mini",
  messages: [{ role: "user", content: "Explain Metal 4 unified memory in 3 bullets." }],
  temperature: 0,
  stream: true,
  // @ts-ignore custom Inkling-2 field
  reasoning_effort: "none",
});

for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
}
```

### C. `curl` (Streaming & Non-Streaming)
```bash
# Streaming SSE
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling2-mini",
    "messages": [{"role": "user", "content": "Write a 5-line C++20 spinlock."}],
    "temperature": 0.0,
    "reasoning_effort": "none",
    "stream": true,
    "stream_options": {"include_usage": true}
  }'

# Health & Metrics
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
curl -s http://127.0.0.1:8000/metrics | python3 -m json.tool
```

### D. Connecting GUI Apps, Agent Frameworks & IDEs
Any tool supporting a **Custom OpenAI Endpoint** works out of the box with:
- **Base URL**: `http://127.0.0.1:8000/v1`
- **API Key**: `local` (or your configured `API_KEY`)
- **Model Name**: `inkling2-mini`

Examples:
- **Open WebUI / AnythingLLM / Cherry Studio / Jan / Raycast**: Add OpenAI-compatible provider with Base URL `http://127.0.0.1:8000/v1`, API key `local`, model `inkling2-mini`.
- **LangChain (`langchain-openai`)**:
  ```python
  from langchain_openai import ChatOpenAI
  llm = ChatOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local", model="inkling2-mini", temperature=0)
  ```
- **Continue.dev / Cline / Roo Code / Aider**:
  ```bash
  OPENAI_API_BASE=http://127.0.0.1:8000/v1 OPENAI_API_KEY=local aider --model openai/inkling2-mini
  ```

---

## 4. Verifying Real Streaming Decoding & Benchmarks

```bash
# Test streaming against the running background service
"$CSPEED_DIR/scripts/test_openai_stream.py" --suite
"$CSPEED_DIR/scripts/test_openai_stream.py" --interactive
"$CSPEED_DIR/scripts/test_openai_stream.py" --prompt "Write a binary search in Rust" --reasoning-effort none

# Direct CLI one-shot, chat, info, and throughput benchmark
"$CSPEED_DIR/bin/cspeed-metal" info
"$CSPEED_DIR/bin/cspeed-metal" chat
"$CSPEED_DIR/bin/cspeed-metal" bench --concurrency 8 --profile
```

---

## 5. Optional: Auto-Start on macOS Login (`launchd`)

If you want `cspeed-metal` always available at `http://127.0.0.1:8000/v1` after reboot, save `~/Library/LaunchAgents/com.cspeed.metal.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.cspeed.metal</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/serve.sh</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>HOST</key><string>127.0.0.1</string>
    <key>PORT</key><string>8000</string>
    <key>PACK</key><string>q4e3-v2</string>
    <key>KV_FORMAT</key><string>int8</string>
    <key>MAX_CONTEXT</key><string>16384</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/run/cspeed-metal.log</string>
  <key>StandardErrorPath</key><string>/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/run/cspeed-metal.log</string>
</dict>
</plist>
```

Load / unload with:
```bash
launchctl load ~/Library/LaunchAgents/com.cspeed.metal.plist
launchctl unload ~/Library/LaunchAgents/com.cspeed.metal.plist
```
