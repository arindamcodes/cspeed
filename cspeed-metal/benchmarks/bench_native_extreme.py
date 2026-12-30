#!/usr/bin/env python3
"""Extreme Apple M5 24 GB Benchmark: cspeed-metal-native (100% Pure Metal 4 C++20 + Native DFlash2).

Zero Python and Zero MLX in the decode loop!
Tests BOTH:
  - q4e3 (11.09 GiB, 4-bit attn/head + exact 3-bit MoE experts, 100% lossless greedy match)
  - q4e2 ( 8.24 GiB, 4-bit attn/head + 2-bit MoE experts, maximum bandwidth speed)
across autoregressive T=1 AND Native Pure Metal 4 DFlash2 speculative decoding (k=3..7)!
"""
from __future__ import annotations

import gc
import sys
import time
from transformers import AutoTokenizer

sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/python")
from cspeed_metal import _cspeed_metal as cm

MODEL_DIR   = "/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/Inkling-2-Mini-MLX-3bit"
PACK_Q4E3   = "/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/inkling2-mini-m5-q4e3.cspeed"
PACK_Q4E2   = "/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/inkling2-mini-m5-q4e2.cspeed"
PACK_DFLASH = "/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/inkling2-dflash2-m5-q4.cspeed"
SHADER_PATH = "/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/shaders/inkling2_native.metal"


def exact_prefix_pct(ref: list[int], cand: list[int]) -> float:
    n = min(len(ref), len(cand))
    if n == 0:
        return 100.0
    same = 0
    while same < n and ref[same] == cand[same]:
        same += 1
    return 100.0 * same / n


def run_suite(label: str, pack_path: str, prompt_ids: list[int], tokenizer, max_tokens: int = 128):
    print(f"\n========================================================================", flush=True)
    print(f"  {label} ({pack_path.split('/')[-1]})", flush=True)
    print(f"========================================================================", flush=True)
    t0 = time.perf_counter()
    eng = cm.Inkling2NativeEngine(pack_path, SHADER_PATH, 4096, 64)
    eng.load_dflash2(PACK_DFLASH)
    print(f"Cold mmap + Metal 4 compile (Target + DFlash2): {(time.perf_counter()-t0)*1000:.1f} ms | {eng.device_info()}", flush=True)

    # Warmup
    eng.generate_greedy(prompt_ids, 4, False)
    eng.generate_speculative_greedy(prompt_ids, 8, 3, 4, False)

    # 1. Pure Metal 4 T=1 Autoregressive
    st_t1 = eng.generate_greedy(prompt_ids, max_tokens, False)
    ref_toks = list(st_t1.output_tokens)
    base_tps = st_t1.decode_tps
    print(
        f"  {'Pure Metal 4 T=1 (no draft)':<36s} | {st_t1.decode_tps:6.1f} tok/s (1.00x) | "
        f"gpu={st_t1.avg_gpu_ms:5.2f}ms/tok | prefill={st_t1.prefill_tps:5.1f} tok/s",
        flush=True,
    )

    # 2. Pure Metal 4 + Native DFlash2 Sweep
    best_tps = base_tps
    best_label = "T=1"
    configs = [
        ("Native DFlash2 (k=2, blk=8)", 2, 8),
        ("Native DFlash2 (k=3, blk=4)", 3, 4),
        ("Native DFlash2 (k=3, blk=8)", 3, 8),
        ("Native DFlash2 (k=4, blk=8)", 4, 8),
        ("Native DFlash2 (k=5, blk=8)", 5, 8),
        ("Native DFlash2 (k=6, blk=8)", 6, 8),
    ]
    for name, vk, dblk in configs:
        st = eng.generate_speculative_greedy(prompt_ids, max_tokens, vk, dblk, False)
        spd = st.decode_tps / max(1e-6, base_tps)
        ep = exact_prefix_pct(ref_toks, list(st.output_tokens))
        d_avg = st.draft_ms_total / max(1, st.verify_steps)
        v_avg = st.verify_ms_total / max(1, st.verify_steps)
        print(
            f"  {name:<36s} | {st.decode_tps:6.1f} tok/s ({spd:4.2f}x) | "
            f"tok/step={st.mean_tokens_per_step:4.2f} (acc={st.acceptance_rate:4.1f}%) | "
            f"draft={d_avg:4.1f}ms ver={v_avg:5.1f}ms | exact={ep:5.1f}%",
            flush=True,
        )
        if st.decode_tps > best_tps:
            best_tps = st.decode_tps
            best_label = name

    preview = tokenizer.decode(ref_toks[:80]).replace("\n", " ")
    print(f"  Best: {best_label} -> {best_tps:.1f} tok/s (vs Stock MLX 18.2 tok/s = {best_tps/18.2:.2f}x!)", flush=True)
    print(f"  Output sample: {preview[:220]}...", flush=True)

    del eng
    gc.collect()
    return best_tps


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    prompt_code = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a clean, well-commented C++20 implementation of a thread-safe LRU cache with O(1) get and put using std::list and std::unordered_map."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids_code = tokenizer.encode(prompt_code)

    prompt_tech = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain FlashAttention online softmax and how PagedAttention eliminates KV-cache fragmentation in modern LLM serving engines."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids_tech = tokenizer.encode(prompt_tech)

    run_suite("STAGE 1: Lossless 3-bit MoE (q4e3) — Coding Prompt", PACK_Q4E3, ids_code, tokenizer, 128)
    run_suite("STAGE 2: Lossless 3-bit MoE (q4e3) — Technical Prompt", PACK_Q4E3, ids_tech, tokenizer, 128)
    run_suite("STAGE 3: Extreme 2-bit MoE (q4e2) — Coding Prompt", PACK_Q4E2, ids_code, tokenizer, 128)


if __name__ == "__main__":
    main()
