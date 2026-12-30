# cspeed-metal — Pure Metal 4 C++20 Inference Engine & OpenAI API for Apple Silicon

**cspeed-metal** is a standalone Pure Metal 4 C++20 / Objective-C++ inference engine for **Inkling-2-Mini** on **Apple Silicon (M5, Metal 4, Unified Memory)**, bringing the core systems innovations of [`arindamcodes/cspeed`](https://github.com/arindamcodes/cspeed) (Blackwell CUDA) + **Basalt** + **Modular MAX** + **DeepGEMM** to macOS.

## Key Benchmarks (MacBook Pro M5 Base, 24 GiB Unified Memory, 129.1 GB/s)

| Engine / Mode | Weights | Decode tok/s | Prefill tok/s | Speedup vs Stock |
|---|---:|---:|---:|---:|
| Stock MLX `Inkling-2-Mini-MLX-3bit` | 13.5 GiB | 18.2 | ~40 | 1.00× |
| **cspeed-metal Pure Metal 4 C++20 (`q4e3`, T=1)** | 11.09 GiB | **28.7** | **99.2** | **1.58×** |
| **cspeed-metal Pure Metal 4 C++20 (`q4e2`, T=1)** | 8.24 GiB | **30.3** | **100+** | **1.66×** |
| **cspeed-metal `q4e3` + Native DFlash2 (`k=4, blk=8`)** | 11.50 GiB | **35.0** | **99.2** | **1.92×** (100% exact greedy parity) |
| **cspeed-metal `q4e3` + Native DFlash2 + Basalt N-gram** | 11.50 GiB | **35–90+** | **99.2** | **1.9×–5×** (repetitive / code-edit workloads) |

## Architecture Highlights

1. **Pure Metal 4 C++20 48-Visit Engine (`src/inkling2_engine.mm`, `shaders/inkling2_native.metal`)**
   - Full Inkling-2-Mini forward pass (16 physical layers × 3 looped visits = 48 visits) dispatched inside a **single `MTLCommandBuffer` + single `MTLComputeCommandEncoder`** (~0.56 ms host overhead, ~96 ms cached `mmap` load).
   - 36 custom MSL 4.0 kernels: 8-lane coalesced 4-bit QLinear & LM Head (`111.2 GB/s`), 3-bit & 16-lane 2-bit MoE (`93.0 GB/s`), Apple M5 `simdgroup_matrix` 8×8 MMA QMM (`inkling2_q4_sgmm`), exact causal conv-history rollback, parallel 32-TG router, and 144-TG loop controllers.
2. **Native Metal 4 DFlash2 Speculative Decoding + Basalt Zero-Compute N-gram Drafter**
   - 5-layer DFlash2 block drafter (`407 MiB` 4-bit `.cspeed` pack) runs entirely on Metal 4 GPU with Top-16 candidate selection (`72.5%–85.1%` acceptance, `3.85 tok/step`, `100.0%` greedy parity).
   - **Basalt N-gram Prompt-Lookup Drafter**: scans prompt + generated history for 4-gram/3-gram matches in microseconds (0 GPU draft compute) while keeping DFlash2's 5-layer context ring synchronized on hits.
   - **Exact Multi-Turn Prefix KV/Conv/DFlash2 Reuse**: consecutive turns extending the same conversation prefix skip re-prefilling shared tokens (`cached_tokens` reported in OpenAI usage).
3. **Modular MAX Paged-KV + Multi-Family Cascade Attention + M5 Metal 4 Neural Accelerators**
   - `PagedKVCacheManager` (`src/paged_kv_manager.cpp`): 32-token blocks, Radix Trie prefix cache, `BoundarySnapshot` pruning, CoW fork, LRU/LFU eviction (`build/test_paged_kv_fuzz` 10K-step fuzz verified).
   - `CascadePlanner` + `shaders/cascade_paged_attn.metal`: Multi-family shared-prefix `simdgroup_matrix` paged attention across `FP16`, `INT8`, and `NVFP4-E2M1`.
   - `shaders/m5_mpp_gemm.metal`: Apple Metal 4 `mpp::tensor_ops::matmul2d` targeting M5 GPU Neural Accelerators.

## CLI Usage (`cspeed-metal`)

```bash
# Inspect hardware, packed models, and runtime config
./bin/cspeed-metal info

# Start/stop/status as a background service (recommended for other apps — see USAGE.md)
./service.sh start
./service.sh status
./service.sh logs
./service.sh stop

# Or run in the foreground on http://127.0.0.1:8000/v1
./serve.sh
# or with custom options:
PORT=8000 PACK=q4e3-v2 KV_FORMAT=nvfp4 MAX_CONTEXT=65536 ./serve.sh
./bin/cspeed-metal serve --host 127.0.0.1 --port 8000 --pack q4e3-v2 --kv-format int8

# One-shot streaming generation
./bin/cspeed-metal run "Explain Apple Silicon unified memory bandwidth in 3 bullets" --reasoning-effort none

# Interactive multi-turn streaming chat (with automatic prefix KV cache reuse)
./bin/cspeed-metal chat --pack q4e3

# Native throughput benchmark (T=1 vs DFlash2 + N-gram)
./bin/cspeed-metal bench --pack q4e3 --max-tokens 160

# Offline .cspeed weight packer (lossless 3-bit MoE or ultra-compact 2-bit MoE + DFlash2)
./bin/cspeed-metal pack --expert-bits 3
./bin/cspeed-metal pack --dflash2
```

## OpenAI-Compatible API

Endpoints:
- `GET /health` — engine status, device info, active pack, prefix cache stats
- `GET /metrics` — request/token/cache/speculative acceptance counters
- `GET /v1/models` — available model aliases
- `POST /v1/chat/completions` — streaming SSE & non-streaming, `reasoning_effort` (`none`/`low`/`medium`/`high`), separate `reasoning_content` + `content`, `prompt_tokens_details.cached_tokens`, `timings`
- `POST /v1/completions` — raw text completions (streaming & non-streaming)

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cogitx-slm-moe",
    "messages": [{"role": "user", "content": "Write a 5-line C++20 spinlock."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "reasoning_effort": "none",
    "stream": true
  }'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
stream = client.chat.completions.create(
    model="cogitx-slm-moe",
    messages=[{"role": "user", "content": "Compare Metal 4 simdgroup_matrix and CUDA wgmma."}],
    max_tokens=256,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

## Build from Source

```bash
cmake -S ~/Desktop/local_model_exps/cspeed-metal -B ~/Desktop/local_model_exps/cspeed-metal/build \
  -DPython3_EXECUTABLE=~/Desktop/local_model_exps/.venv/bin/python3
cmake --build ~/Desktop/local_model_exps/cspeed-metal/build -j
~/Desktop/local_model_exps/.venv/bin/pip install --no-build-isolation --no-deps -e ~/Desktop/local_model_exps/cspeed-metal
```
