# CogitX-Speed — Gemma 4 12B QAT + 24-Group Cascade + Engram Reproduction Guide

This guide covers everything required to reproduce the **`engram_gemma` (`gemma_engram`)** branch results:
- **Gemma 4 12B-it QAT (FP8)** serving (`cogitx-gemma4-12b`) at **128K context**, **64 concurrent slots**, and **100% tool-calling parity** (`--no-grammar` + tolerant Gemma 4 dialect parser)
- **24-Experience Cascade Prefix Sharing** (`kMaxCascadeGroups = 24`, `kMaxCascadeTiles = 192`) with permanent VRAM root prefix pinning
- **DeepSeek-Style Engram Acceleration (Zero Retraining)**:
  - **Option C — `GlobalEngramDrafter`** ([`include/basalt/spec/engram_drafter.hpp`](include/basalt/spec/engram_drafter.hpp)): Always-on `48 MiB` L3-resident lock-free CPU N-gram speculative drafter (`< 1 µs` lookup, `0` VRAM overhead, lossless target-verified drafting)
  - **Option A — `EngramSessionManager`** ([`serve/engram_memory.py`](serve/engram_memory.py)): Opt-in CPU-resident deduplicated factual/tool memory for post-compaction & long-context recall without invalidating pinned KV prefixes
- **CogitX-Speed Impact & Token Savings Dashboard** ([`serve/impact_dashboard.py`](serve/impact_dashboard.py)) + **CogitX-Speed Console** (`/console`) mounted together on port `8001`

---

## 1. Tested Hardware & Software Requirements

| Component | Tested Production Environment | Minimum / Notes |
|---|---|---|
| **GPU** | NVIDIA RTX PRO 6000 Blackwell Server Edition (`97,887 MiB` / `96 GiB`, `sm_120`) | Any Blackwell GPU (`sm_120` or `sm_121`). `96 GiB` VRAM recommended for `18–24` pinned `8K` experiences at `C=64`; scale `--max-running` down on smaller GPUs |
| **Driver / CUDA** | NVIDIA Driver `595.112.07`, **CUDA Toolkit `13.2`** (`/usr/local/cuda/bin/nvcc`) | NVIDIA R580+ driver, **CUDA 13.0+** (`nvcc` + cuBLAS) |
| **CPU** | 16 vCPU AMD EPYC 9575F (`256 MiB` L3 cache) | `>= 64 MiB` L3 cache recommended so the `48 MiB` `GlobalEngramDrafter` hash table stays L3-resident |
| **System RAM** | `172 GiB` | `>= 128 GiB` with default `--conversation-cache-mib 65536 --checkpoint-pool-mib 32768`; lower those two flags proportionally on `32–64 GiB` hosts |
| **OS & Toolchain** | Ubuntu 24.04, CMake `3.28.3`, Ninja, GCC `13.3.0`, Python `3.12+`, [`uv`](https://docs.astral.sh/uv/), `tmux` | Linux x86_64/ARM64, CMake `3.28+`, GCC `13+` |
| **Disk Space** | `~50 GiB` free | `~25 GiB` temporary during conversion + `14 GiB` final packed `.basalt` file |

---

## 2. Models to Download

> **HuggingFace License Note:** Gemma 4 weights require accepting Google's Gemma 4 license on HuggingFace and authenticating with `huggingface-cli login` (or setting `HF_TOKEN=hf_...`).

### Required Downloads (Production Gemma 4 12B QAT + Assistant Drafter)

| Artifact | Source Repo / Command | Size | Purpose |
|---|---|---:|---|
| **1. Base Model (Recommended: HF QAT Checkpoint)** | [`google/gemma-4-12B-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized) *(or [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it))* | `~24 GB` | Official QAT model weights + `config.json`, `tokenizer.json`, `chat_template.jinja` |
| **2. Speculative Drafter (`--spec 4`)** | [`google/gemma-4-12B-it-assistant`](https://huggingface.co/google/gemma-4-12B-it-assistant) | `838 MB` | Official Google assistant drafter packed into `.basalt` for `2.5–3×` decode acceleration alongside CPU Engram drafting |
| *(Optional Alternative A)* Ollama QAT GGUF | `ollama pull gemma4:12b-it-qat` (blob `sha256-faff1a63667fac17ac5e777f47114688fcefea96e220e211aaa8d62c2c4561f1`) | `6.98 GB` | Exact 1:1 Ollama Q4_0 QAT weights (dequantized on CPU via `tools/convert/gguf_to_gemma4_ckpt.py`) |
| *(Optional Alternative B)* Pre-Packed 26B MoE | [`jesdga/Gemma-4-Basalt`](https://huggingface.co/jesdga/Gemma-4-Basalt) (`Gemma-4-26B-A4B-it-NVFP4-F8.basalt`) | `18 GB` | Ready-to-run 26B-A4B MoE pack (no conversion needed; note 12B QAT is preferred for strict production tool-calling parity) |

### Download Commands

```bash
mkdir -p /root/cspeed-models
export HF_TOKEN=hf_your_token_here   # after accepting Google's Gemma 4 license on HuggingFace

# Install huggingface_hub CLI if not already available
pip install -U "huggingface_hub[cli]"

# 1. Download official Gemma 4 12B-it QAT base checkpoint
huggingface-cli download google/gemma-4-12B-it-qat-q4_0-unquantized \
  --local-dir /root/cspeed-models/gemma-4-12B-it-qat-hf

# 2. Download official Gemma 4 12B-it Assistant speculative drafter (838 MB)
huggingface-cli download google/gemma-4-12B-it-assistant \
  --local-dir /root/cspeed-models/gemma-4-12B-it-assistant
```

---

## 3. Clone, Build Engine & Sync Python `.venv`

```bash
git clone -b engram_gemma https://github.com/arindamcodes/cspeed.git /root/cspeed
cd /root/cspeed

# 1. Configure & compile the C++/CUDA Blackwell engine + Gemma 4 GPU parity test
#    Use CUDA_ARCH=120 for RTX PRO 6000 / RTX 50-series (x86_64), or 121 for DGX Spark (ARM64)
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=gemma4 \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=ON \
  -DBASALT_BUILD_BENCH=ON

cmake --build build --target basalt gemma4_kernels_parity -j "$(nproc)"

# 2. Create the Python API server environment (.venv)
uv sync

# 3. Verify Blackwell Gemma 4 Cascade/SWA/FP8 kernel parity before serving
./build/gemma4_kernels_parity
```

Expected parity output: all tests `ok` (including `G=16` independent-first NaN-poisoned Cascade test and `~557 TFLOPS` peak).

---

## 4. Convert & Pack the Model into `.basalt` (`~14 GiB`)

### Path A — Direct from HuggingFace Checkpoint (Recommended, Zero External Dependencies)

```bash
cd /root/cspeed

# Pack FP8 dense weights + FP32 norms + Assistant drafter (~14 GiB final file)
# (Add --mlp-nvfp4 if you want NVFP4 dense MLPs at ~10 GiB for lower weight bandwidth)
.venv/bin/python tools/convert/convert.py \
  --checkpoint /root/cspeed-models/gemma-4-12B-it-qat-hf \
  --drafter /root/cspeed-models/gemma-4-12B-it-assistant \
  --out /root/cspeed-models/Gemma-4-12B-it-QAT-F8.basalt \
  --name "Gemma-4-12B-it-QAT-F8" \
  --force
```

### Path B — Exact 1:1 Conversion from Ollama `gemma4:12b-it-qat` Q4_0 GGUF

If you already run `ollama pull gemma4:12b-it-qat` and want exact weight-for-weight parity with Ollama's `Q4_0` + `Q6_K` GGUF blob (`sha256-faff1a63...`):

```bash
# 1. Dequantize Ollama Q4_0/Q6_K GGUF -> HF BF16/F32 safetensors on CPU (~3–5 min)
#    Requires a directory containing ggufmini.py via --ggufmini-dir
.venv/bin/python tools/convert/gguf_to_gemma4_ckpt.py \
  --gguf /usr/share/ollama/.ollama/models/blobs/sha256-faff1a63667fac17ac5e777f47114688fcefea96e220e211aaa8d62c2c4561f1 \
  --ref /root/cspeed-models/gemma-4-12B-it-qat-hf \
  --out /tmp/gemma4-12b-qat-bf16 \
  --ggufmini-dir /path/to/dir-with-ggufmini

# 2. Pack into FP8 .basalt with the Assistant drafter
.venv/bin/python tools/convert/convert.py \
  --checkpoint /tmp/gemma4-12b-qat-bf16 \
  --drafter /root/cspeed-models/gemma-4-12B-it-assistant \
  --out /root/cspeed-models/Gemma-4-12B-it-QAT-F8.basalt \
  --name "Gemma-4-12B-it-QAT-F8" \
  --force
```

---

## 5. Launch Production Serving & Impact Dashboard

### 5.1 Start the Inference Server (`tmux` session `speed`, port `8001`)

[`serve_cogitx_12b_qat.sh`](serve_cogitx_12b_qat.sh) launches the exact production configuration:

```bash
tmux new-session -d -s speed "/root/cspeed/serve_cogitx_12b_qat.sh"
```

Key flags in [`serve_cogitx_12b_qat.sh`](serve_cogitx_12b_qat.sh) and why each matters:
- `--alias cogitx-gemma4-12b`: OpenAI API model name expected by production harnesses.
- `--kv fp8 --kv-pool auto`: FP8 KV cache with preallocated Blackwell VMM reservoir (`~87 GiB` VRAM active on 96 GiB card) enabling **permanent VRAM root prefix pinning** for up to **24 concurrent `8K` experiences**.
- `--max-context 131072 --max-running 64 --max-queue 256 --fit-max-tokens`: 128K context window, 64 simultaneous decode slots.
- `--no-grammar`: **Critical for Gemma 4 tool calling** — disables strict token-level grammar loops and relies on our patched tolerant `Gemma4Parser` ([`serve/models/gemma4.py`](serve/models/gemma4.py)) which handles both native `<|"|>` delimiters and standard JSON quotes.
- `--reasoning-effort none`: Prevents tool-calling turns from burning `max_tokens` inside `<|channel>thought` (clients can still override per request).
- `--spec 4`: Enables speculative drafting (`google/gemma-4-12B-it-assistant` + automatic `48 MiB` L3 `GlobalEngramDrafter`).
- `--conversation-cache-mib 65536 --checkpoint-pool-mib 32768 --session-headers X-Session-Id`: Host-RAM multi-turn KV boundary snapshots keyed by session ID.

### 5.2 Start the CogitX-Speed Impact & Token Savings Dashboard (`tmux` session `dashboard`)

The dashboard runs on loopback `127.0.0.1:8002` and is automatically reverse-proxied by [`serve/handler.py`](serve/handler.py) on port `8001` (no extra firewall port needed):

```bash
tmux new-session -d -s dashboard \
  "/root/cspeed/.venv/bin/python /root/cspeed/serve/impact_dashboard.py \
    --host 127.0.0.1 --port 8002 \
    --basalt-url http://127.0.0.1:8001 \
    --state-file /root/cspeed/impact_dashboard_state.json"
```

### Live Endpoints (All on Port `8001`)
- **Impact & Token Savings Dashboard**: `http://<HOST>:8001/` or `http://<HOST>:8001/#comparison` (live OpenRouter frontier pricing + USD/INR FX + Cloud Cache Realism toggle `0% / 25% / 100%`)
- **CogitX-Speed Telemetry Console**: `http://<HOST>:8001/console`
- **OpenAI-Compatible API**: `http://<HOST>:8001/v1/chat/completions`, `/v1/models`, `/v1/completions`

---

## 6. Using Engram Features (Option C + Option A)

1. **Option C — `GlobalEngramDrafter` (Always-On, Zero Config)**
   - Compiled directly into `bin/basalt` ([`include/basalt/spec/engram_drafter.hpp`](include/basalt/spec/engram_drafter.hpp), wired in [`src/program/serve/slot_window.cpp`](src/program/serve/slot_window.cpp), [`batch_round.cpp`](src/program/serve/batch_round.cpp), [`session_engine.cpp`](src/program/serve/session_engine.cpp)).
   - Automatically indexes repeated tool schemas, JSON structures, and recurring experience continuations across all 64 slots in a lock-free `48 MiB` L3-resident table (3-to-8-gram matching, up to 8 drafted tokens/step).
   - **Strictly lossless**: every drafted token is verified in parallel by the target model; exact output tokens are bit-for-bit identical to non-Engram decoding.

2. **Option A — `EngramSessionManager` (Opt-In Factual/Tool Recall)**
   - Enable **per request** by adding `"engram_memory": true` (and a stable `X-Session-Id` header or `"session_id"` body field) to `/v1/chat/completions`, OR enable **globally** by exporting `COGITX_ENGRAM_MEMORY=1` before launching `serve_cogitx_12b_qat.sh`.
   - Extracts and deduplicates structured facts/IDs/tool outputs into CPU RAM and injects compact recall into the **last user turn only** (leaving the pinned `8K` system + tool-definition KV prefix 100% intact for `96%–99.5%` prefix cache hits).

---

## 7. Verification & Benchmark Commands

```bash
cd /root/cspeed

# 1. GPU kernel parity (Cascade G=16, SWA, FP8 GEMM, NaN-poisoned mixed-batch guard)
./build/gemma4_kernels_parity

# 2. Gemma 4 tool-calling parser unit tests
.venv/bin/python -m pytest serve/tests/test_gemma4_dialect.py

# 3. Standalone C++ L3 GlobalEngramDrafter microbenchmark
g++ -O3 -std=c++20 -Iinclude tools/engram_draft_cpu_bench.cpp -o /tmp/engram_bench && /tmp/engram_bench

# 4. CPU-first Option A (Engram factual recall) + Option C trace benchmark against live server
.venv/bin/python tools/bench_engram_cpu_ab.py

# 5. Full 18-Experience C=64 Concurrency + Tool Calling + Warm Engram + Option A Live API Benchmark
.venv/bin/python tools/bench_18exp_engram.py

# 6. 8-Experience growing context (8K -> 124K) benchmark
.venv/bin/python benchmarks/paged-kv/bench_8exp_growing_124k.py

# 7. Cartesian Grocery 64-Shopper End-to-End GPU Benchmark (Ramp, Steady 64, 12K-124K Long Histories,
#    Compaction Engram A/B + Cross-User Isolation, Idle Return, Burst 64->96->128->64)
#    Diagnostic run (~12 min, 0.15x stress pacing):
.venv/bin/python benchmarks/cartesian_grocery/bench_cartesian_grocery.py --mode diagnostic --url http://127.0.0.1:8001
#    Full production soak run (20m Ramp + 60m Steady 64 + Long Histories + 5m Idle Return + 20m Burst, 1.0x human pacing):
.venv/bin/python benchmarks/cartesian_grocery/bench_cartesian_grocery.py --mode full --url http://127.0.0.1:8001
```

### Reference Results (RTX PRO 6000 Blackwell `96 GiB`, `Gemma-4-12B-it-QAT-F8.basalt`)

| Benchmark / Check | Measured Result |
|---|---|
| `gemma4_kernels_parity` (incl. `G=16` mixed independent + Cascade) | **ALL OK** (`557.5 TFLOPS` peak) |
| `18`-Experience VMM Root Prefix Pinning (`18 × 8K` distinct prompts) | **18/18 pinned** (`87.0 / 97.9 GiB` VRAM), `99.3%–99.5%` cache hit |
| `C=64` Concurrent Q&A across 18 experiences (`8K` prompt) | **`39.5 tok/s`** p50/user · **`1,438 tok/s`** aggregate · `0/64` `<pad>` |
| `C=64` Concurrent Tool Calling across 18 experiences | **`64/64` (`100%`)** valid structured tool calls · `0/64` `<pad>` |
| `C=1` Warm Engram @ `8K` context (Q&A / Tool Calling) | **`541.1 tok/s`** (`draft_len=8.50`) / **`508.9 tok/s`** (`draft_len=7.40`) |
| **Cartesian Grocery Steady 64 (`1.0×` human pacing, `8K` shared prefix)** | **First card `p95=1.08s`** (`≤5s`) · **First visible `p95=1.85s`** (`≤3s`) · **Simple `p95=5.30s`** (`≤8s`) · **Complex `p95=6.72s`** (`≤20s`) · **`100.0%` turns & tool args** · **`99.24%` cache** · **`0` blockers** |
| **Cartesian Grocery Long Histories (`16×12K..2×124K` = `1.79M` KV tok)** | **`64/64` OK** (`0` OOM, `0` preemptions) · **Compaction recall `12/12` (`100%`) via `X-Session-Id` header** · **Cross-user leakage `0/12`** |
| **Cartesian Grocery Idle Return (`32` pause → `32` new → `32` return)** | **`32/32` (`100%`) cart recall** · `p95=4.27s` · `98.7%` cache hit |
| **Cartesian Grocery Extreme Stress (`0.15×`, `553.2 turns/min`) + Burst `128`** | **`3,834/3,834` (`100%`) real turns OK** · `0` evictions · `restored_ms=7.2ms` |

---

## 8. Rollback Checkpoint

If you ever need the verified **pre-Engram** Gemma 4 12B QAT baseline, check out tag `pre-engram-12b-qat-prod`:

```bash
git checkout pre-engram-12b-qat-prod
```
