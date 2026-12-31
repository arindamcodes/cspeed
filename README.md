# cspeed — High-Concurrency Blackwell Inference Engine (Paged-KV + PTX FP4 + Cascade Tensor-Core Attention)

> **Gemma 4 12B QAT + 24-Group Cascade + Engram (`engram_gemma` / `gemma_engram`):**
> See **[`README_GEMMA_ENGRAM.md`](README_GEMMA_ENGRAM.md)** for the complete model download list (`google/gemma-4-12B-it-qat-q4_0-unquantized`, `google/gemma-4-12B-it-assistant`, Ollama QAT GGUF conversion), Blackwell CUDA 13 build steps, `serve_cogitx_12b_qat.sh` & Impact Dashboard launch commands, and `C=64` / `541 tok/s` Engram benchmark reproduction steps.

**cspeed** is an ultra-optimized Blackwell CUDA inference server for **Inkling-2-Mini (26B MoE, NVFP4-MX8)** (`cogitx-slm-moe`) built on top of Basalt v0.8.0 (MIT License), engineered for **high-concurrency multi-user & long-context agentic serving** over an **OpenAI-compatible API**.

### Key Engineering Features

- **Modular MAX-Style `PagedKVCacheManager`** ([`paged_kv_manager.hpp`](include/basalt/core/paged_kv_manager.hpp), [`paged_kv_manager.cpp`](src/core/paged_kv_manager.cpp))
  - 32-token physical KV blocks (`kKvBlockSize = 32`) eliminating per-slot internal fragmentation.
  - Compact **Radix Trie prefix cache** with mid-edge splitting, zero-copy multi-user prefix sharing, and hybrid RAM `BoundarySnapshot` caching (40 sliding-window rings + short-conv rings + DSpark drafter KV & INT8 scales).
  - **Linear-branch snapshot pruning + dynamic host-RAM cap (`--paged-kv-snapshot-mib`)**: automatically prunes superseded earlier-turn snapshots as a resident chat advances sequentially (`2K → 128K`) while protecting the shared system-prompt root and multi-user fork points — keeping 64 resident chat users in `~5.7 GiB` host RAM instead of accumulating per-turn copies.
  - **Copy-on-Write (CoW)** block forking (`copy_kv_block_pair`) when concurrent requests diverge mid-block.
  - Pluggable leaf-first cascading **LRU** and **LFU** eviction (`--paged-kv-eviction lru|lfu`) with strict active-sequence refcount pinning (`busy_blocks`).
- **Native Blackwell `sm_120a` / `sm_121a` PTX FP4 Kernels** ([`attn_common.cuh`](src/models/inkling2/kernels/attn_common.cuh), [`attn_prompt.cu`](src/models/inkling2/kernels/attn_prompt.cu), [`prep.cuh`](src/models/inkling2/kernels/prep.cuh))
  - Replaces software bit-shift NVFP4 unpacking with inline PTX `cvt.rn.f16x2.e2m1x2` + `mul.rn.f16x2` (single-cycle `F2FP.F16.E2M1.UNPACK_B` SASS) and branchless `cvt.rn.satfinite.e2m1x2.f32` KV quantization.
- **Multi-Family Shared-Prefix Cascade Tensor-Core Decode Attention** ([`attn_cascade.cuh`](src/models/inkling2/kernels/attn_cascade.cuh), [`session_decode.cpp`](src/models/inkling2/session_decode.cpp))
  - FlashAttention-2 warp-split-M (`BM=64`, register-direct QK → online softmax → P-pack → PV, `34.8 KiB` smem) supporting up to **8 distinct shared-prefix families + independent unshared users inside the same batch** via a device-resident `CascadePlan`. Each shared family reads & dequantizes its common physical KV blocks **once** across `FP16`, `FP8`, `INT8`, and `NVFP4`, while independent users run full split-K in the same tail + `attn_combine_kernel` pass.
  - 100% CUDA-Graph safe (keyed only on `(cascade_total_tiles, cascade_has_independent)` — independent of exact prefix lengths or non-leader slot IDs).
- **Slot-Agnostic Batch Execution & GPU Event Ordering** ([`batch_driver.hpp`](include/basalt/model/batch_driver.hpp), [`dspark_batch.cpp`](src/models/inkling2/dspark_batch.cpp), [`session_state.cpp`](src/models/inkling2/session_state.cpp))
  - Replaces `N-1` blocking host `cudaStreamSynchronize` calls per batch with non-blocking GPU-side `cudaEventRecord`/`cudaStreamWaitEvent`.
  - Routes per-segment target (`SegCaches::c_d`) and DSpark (`DsCommitSegsDev`) cache pointers through stable device tables updated only on session-list change, plus incremental (`first_diff`) block-table H2D uploads and built-in batch CUDA Graph replay telemetry (`hits / total`, captures).
- **INT8 Compressed DSpark Drafter KV (`dspark_kv_int8`)** ([`model.hpp`](src/models/inkling2/model.hpp), [`memory_plan.cpp`](src/models/inkling2/memory_plan.cpp))
  - Automatically compresses DSpark drafter full-KV from FP16 (`4 KiB/tok`) to INT8 (`2 KiB/tok`) in both `fp8` and `nvfp4` target KV modes, cutting DSpark KV VRAM & snapshot overhead by 50% and expanding physical full-KV capacity to **322K tokens (`fp8`)** and **516K tokens (`nvfp4`)** on a 31 GiB GPU with zero accuracy or acceptance loss.
- **Wide-Batch Compact GPU Expert Tile Descriptors** ([`expert_tile.cuh`](src/kernels/cuda/expert_tile.cuh), [`experts.cu`](src/models/inkling2/kernels/experts.cu))
  - Single-warp GPU tile descriptor builder (`build_tiles_kernel<TT>`) providing `O(1)` tile-to-expert lookup for wide batches (`pairs >= 1024`) while preserving zero extra launch overhead at small concurrency (`C=1..16`).
- **Fused Solo Paged Cluster & Block-Table L2 Prefetch** ([`attn_window.cuh`](src/models/inkling2/kernels/attn_window.cuh), [`glue.cu`](src/models/inkling2/kernels/glue.cu))
  - Block-table-aware `cp.async.bulk.prefetch.L2.global` read-ahead into Blackwell's L2 cache during `mix_norm` + projections.

---

## Quick Start (Build -> Download Model -> Serve OpenAI API)

### Prerequisites
- NVIDIA Blackwell GPU (`sm_120` RTX PRO 6000 / RTX 50-series, or `sm_121` DGX Spark / RTX Spark N1X), NVIDIA R580+ driver, **CUDA 13.0+** (`nvcc` + cuBLAS).
- Linux (or WSL2 Ubuntu 24.04 on Windows 11 ARM64/x64), CMake 3.28+, Ninja, GCC 13+, Python 3.12+, and [`uv`](https://docs.astral.sh/uv/) for the API server `.venv`.

### 1. Clone & Build
```bash
git clone https://github.com/arindamcodes/cspeed.git
cd cspeed

# Build engine + Paged-KV/Cascade unit & GPU parity tests, and sync Python .venv
./scripts/paged-kv/build.sh --venv --test
```

### 2. Download the Model Pack (~19 GB)
Downloads `Inkling-2-Mini-NVFP4-MX8.basalt` from Hugging Face (`jesdga/Inkling-2-Mini-Basalt`) into `./models/`:
```bash
./scripts/paged-kv/download_model.sh

# Optional overrides:
# MODEL_DIR=/path/to/models HF_TOKEN=hf_xxx ./scripts/paged-kv/download_model.sh
```

### 3. Start the OpenAI-Compatible API Server (Env-Configurable)
Configure `PORT` and any engine parameters directly via environment variables:

```bash
# Default: port 8000, FP8 KV (fastest concurrent throughput), max 16 running
PORT=8000 ./scripts/paged-kv/serve.sh

# RTX PRO 6000 Blackwell 96 GB — 64 resident chat users growing 2K -> 128K (NVFP4 fits all 64 @ 128K in VRAM!)
PORT=8000 HOST=0.0.0.0 KV_FORMAT=nvfp4 MAX_CONTEXT=131072 MAX_RUNNING=24 MAX_QUEUE=128 PAGED_KV_EVICTION=lru ./scripts/paged-kv/serve.sh

# Custom port + LFU eviction + Bearer API key
PORT=8080 KV_FORMAT=fp8 PAGED_KV_EVICTION=lfu API_KEY=my-secret ./scripts/paged-kv/serve.sh
```

#### Environment Variables for `scripts/paged-kv/serve.sh`

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8000` | HTTP port for the OpenAI API server |
| `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN/container access) |
| `MODEL_PATH` | `./models/Inkling-2-Mini-NVFP4-MX8.basalt` | Path to `.basalt` model pack |
| `MODEL_ALIAS` | `cogitx-slm-moe` | OpenAI model ID exposed on `/v1/models` |
| `KV_FORMAT` | `fp8` | KV cache format: `fp8` (fastest), `nvfp4` (max capacity — 10 KiB/tok), `int8`, `fp16` |
| `MAX_CONTEXT` | `32768` | Maximum context length per request (supports up to `131072` / `262144`) |
| `MAX_RUNNING` | `16` | Maximum simultaneously decoding sequences (up to `64`) |
| `MAX_QUEUE` | `64` | Maximum queued HTTP requests |
| `PAGED_KV` | `true` | Enable Modular MAX-style Paged-KV + Radix Trie + Cascade TC attention |
| `PAGED_KV_EVICTION` | `lru` | Unreferenced Radix leaf eviction policy: `lru` or `lfu` |
| `PAGED_KV_BLOCKS` | `0` | Fixed 32-token block count (`0` = auto from available KV VRAM pool) |
| `PAGED_KV_SNAPSHOT_MIB` | `0` | Host RAM cap in MiB for hybrid boundary snapshots (`0` = auto: 25% of RAM, 2–32 GiB) |
| `REASONING_EFFORT` | `none` | Default `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high`, `max` |
| `VRAM_RESERVE_MIB` | `2048` | VRAM headroom reserved for OS/display |
| `RAM_RESERVE_MIB` | `2048` | System RAM headroom reserved |
| `API_KEY` | *(empty)* | Optional Bearer token required on `/v1/*` |

---

## Using the OpenAI-Compatible API

### Smoke Test (Health, `/v1/models`, Chat, 4-Way Shared-Prefix Concurrency)
```bash
PORT=8000 python3 ./scripts/paged-kv/test_openai_api.py
```

### `curl`
```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cogitx-slm-moe",
    "messages": [{"role": "user", "content": "Explain PagedAttention in 3 bullets."}],
    "reasoning_effort": "none",
    "max_tokens": 256,
    "stream": false
  }'
```

### Python OpenAI SDK (Streaming, Tool Calling & Reasoning)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")

stream = client.chat.completions.create(
    model="cogitx-slm-moe",
    messages=[{"role": "user", "content": "Write a CUDA warp reduction helper."}],
    max_tokens=512,
    stream=True,
    stream_options={"include_usage": True},
    extra_body={"reasoning_effort": "medium"},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

---

## Verified Benchmarks (NVIDIA RTX Spark N1X — Blackwell `sm_121`, 31 GiB VRAM)

### Decode Attention Kernel Roofline (8,192 shared prefix + 256 tail, `inkling2_roofline_probe`)

| KV Format & Slots | Pre-Opt Paged-KV | **Blackwell PTX + Cascade TC** | Kernel Speedup |
|---|---:|---:|---:|
| **NVFP4 @ C=16** | `0.735 ms` (`2.26 TFLOPS`) | **`0.101 ms`** (`16.46 TFLOPS`, `1,715 GB/s`) | **7.28×** |
| **NVFP4 @ C=32** | `1.478 ms` (`2.25 TFLOPS`) | **`0.247 ms`** (`13.47 TFLOPS`, `1,403 GB/s`) | **5.98×** |
| **FP8 @ C=16** | `0.625 ms` (`2.66 TFLOPS`) | **`0.149 ms`** (`11.15 TFLOPS`, `1,859 GB/s`) | **4.19×** |
| **FP8 @ C=32** | `1.259 ms` (`2.64 TFLOPS`) | **`0.273 ms`** (`12.16 TFLOPS`, `2,026 GB/s`) | **4.61×** |
| **INT8 @ C=16** | `0.816 ms` (`2.04 TFLOPS`) | **`0.177 ms`** (`9.41 TFLOPS`, `1,764 GB/s`) | **4.61×** |
| **INT8 @ C=32** | `1.666 ms` (`1.99 TFLOPS`) | **`0.324 ms`** (`10.25 TFLOPS`, `1,922 GB/s`) | **5.14×** |

### End-to-End 26B Concurrent HTTP Serving (~10.8K Shared System Prompt, `max_tokens=192`, DSpark ON)

| Configuration | C=1 User tok/s | C=8 Agg tok/s | **C=16 Wall** | **C=16 Agg tok/s (User)** | **C=16 TTFT p95** | Speedup vs Stock |
|---|---:|---:|---:|---:|---:|---:|
| Stock Basalt v0.8.0 (`int8`) | `77.8` | `59.7` | `46.37s` | `66.3` (`6.7/u`) | `29,885 ms` | `1.00×` |
| **cspeed (`fp8` + Cascade)** | `76.2` | **`189.1`** | **`11.98s`** | **`256.4`** (**`19.6/u`**) | **`1,603 ms`** | **`3.87×`** |
| **cspeed (`int8` + Cascade)** | **`78.6`** | `175.4` | **`14.59s`** | **`210.6`** (`17.6/u`) | **`1,561 ms`** | **`3.18×`** |
| **cspeed (`nvfp4` + Cascade)** | `71.7` | `180.5` | **`15.14s`** | **`202.8`** (`17.9/u`) | **`1,890 ms`** | **`3.06×`** (456K KV cap) |

### Multi-Family Mixed Batch & 40-Request Slot-Churn Serving (`bench_mixed_families.py`, DSpark INT8 KV ON)

Workload: **Mixed `7+4+4+1`** runs 3 concurrent shared-prefix families (~9.1K, ~6.4K, ~10.3K tokens) **plus 1 independent unshared user** simultaneously in the same batch; **Slot Churn** drives 40 staggered requests (`64..192` tokens) across 16 concurrent slots.

| Mode & KV Pool Capacity | Mixed `7+4+4+1` (16/16) | **40-Req Slot Churn @ 16 Slots** | Cache Hit (Mixed / Churn) |
|---|---:|---:|---:|
| **cspeed `fp8`** (`322K` tok KV pool) | **`194.5 tok/s`** (`19.6/u`, `15.66s`) | **`132.9 tok/s`** (`12.5/u`, `38.52s`, p50 TTFT `2.04s`) | `98.7%` / **`99.4%`** |
| **cspeed `nvfp4`** (**`516K` tok** KV pool) | **`188.3 tok/s`** (`19.4/u`, `16.28s`) | **`135.9 tok/s`** (`12.9/u`, `37.62s`, p50 TTFT `2.53s`) | `98.7%` / **`99.4%`** |

### Accuracy & Verification
- **20-Task Objective Accuracy Suite** (5 NIAH @ 6K + 5 Math + 5 Code + 5 JSON): `fp8`, `nvfp4`, and `int8` all score **19/20** with **20/20 character-for-character match to Stock FP16**.
- **`--diag-batch-check` (4 slots, `--paged-kv`)**: PASS on `nvfp4`, `fp8`, and `int8`.
- **Unit & GPU Parity Tests**: `./build/paged_kv_manager_test` (10K-step invariant fuzz + 64-resident-user linear snapshot pruning test) and `./build/inkling2_paged_kv_parity` (FP16/FP8/INT8/NVFP4 + Cascade GPU parity).

---

## Reproducing Benchmarks
```bash
# 1. GPU roofline & Cascade microbenchmark
./build/inkling2_roofline_probe

# 2. Concurrent HTTP multi-user benchmark against a running server
PORT=8000 python3 ./benchmarks/paged-kv/bench_concurrent.py \
  --url http://127.0.0.1:8000/v1 --model cogitx-slm-moe --levels 1,4,8,16

# 3. Multi-family mixed batch (7+4+4+1) + 40-request slot-churn benchmark
PORT=8000 python3 ./benchmarks/paged-kv/bench_mixed_families.py \
  --url http://127.0.0.1:8000/v1 --model cogitx-slm-moe --max-tokens 192
```

## License & Attribution
Built on top of [Basalt v0.8.0](https://github.com/jesdga95/basalt) (MIT License, Copyright (c) 2026 Jesús Gulfo). See [`LICENSE`](LICENSE).
