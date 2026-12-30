#!/usr/bin/env python3
"""Verify exact numerical logit & token parity of cspeed-metal-native (Pure Metal 4 C++20)
against the reference MLX Inkling-2-Mini model, and print real prompt decode text & tok/s!
"""
from __future__ import annotations

import gc
import sys
import time
import numpy as np
import mlx.core as mx

sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/python")
sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/omlx")

from cspeed_metal import _cspeed_metal as cm
from cspeed_metal.inkling2_turbo import (
    compress_attn_and_head_4bit,
    load_inkling2_base,
)
from mlx_lm.models.cache import make_prompt_cache

PACK_PATH = "/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/inkling2-mini-m5-q4e3.cspeed"
SHADER_PATH = "/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/shaders/inkling2_native.metal"


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    print("=== 1. Running Reference MLX Model (4-bit attn/head + fp16) ===", flush=True)
    model, tokenizer, _ = load_inkling2_base()
    compress_attn_and_head_4bit(model, cast_fp16=True)

    messages = [
        {"role": "user", "content": "Write a concise C++20 thread-safe LRU cache with O(1) get and put."}
    ]
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_str)
    print(f"Prompt tokens ({len(prompt_ids)}): {prompt_ids[:12]} ...", flush=True)

    # Run MLX reference prefill + 8 decode steps
    cache = make_prompt_cache(model)
    inp = mx.array([prompt_ids], dtype=mx.int32)
    ref_logits_pre = model(inp, cache=cache)
    mx.eval(ref_logits_pre)
    ref_logits_list = [np.array(ref_logits_pre[0, -1, :200058].astype(mx.float32))]
    ref_toks = [int(np.argmax(ref_logits_list[0]))]

    tok = ref_toks[0]
    for _ in range(8):
        rl = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        mx.eval(rl)
        l_np = np.array(rl[0, -1, :200058].astype(mx.float32))
        ref_logits_list.append(l_np)
        tok = int(np.argmax(l_np))
        ref_toks.append(tok)

    # Free MLX model completely before loading native mmap engine!
    del model, cache, ref_logits_pre, inp
    gc.collect()
    mx.clear_cache()

    print("\n=== 2. Loading Pure Metal 4 C++20 Native Engine (mmap) ===", flush=True)
    t0 = time.perf_counter()
    eng = cm.Inkling2NativeEngine(PACK_PATH, SHADER_PATH, 4096, 64)
    t_load = (time.perf_counter() - t0) * 1000.0
    print(f"Loaded in {t_load:.1f} ms | {eng.device_info()}", flush=True)

    # Prefill parity
    eng.reset()
    st0 = eng.forward(prompt_ids, False, False)
    nat_l0 = eng.get_logits(0)
    nat_tok0 = st0.next_token

    ref_l0 = ref_logits_list[0]
    c0 = cos_sim(ref_l0, nat_l0)
    mae0 = float(np.mean(np.abs(ref_l0 - nat_l0)))
    maxe0 = float(np.max(np.abs(ref_l0 - nat_l0)))
    print(
        f"\n[Prefill Parity] cos={c0:.6f} mae={mae0:.5f} max_err={maxe0:.4f} | "
        f"ref_top1={ref_toks[0]} ({ref_l0[ref_toks[0]]:.3f}) vs nat_top1={nat_tok0} ({nat_l0[nat_tok0]:.3f}) | "
        f"MATCH={ref_toks[0] == nat_tok0}",
        flush=True,
    )
    print(
        f"  ref_top5={np.argsort(ref_l0)[-5:][::-1].tolist()} | "
        f"nat_top5={np.argsort(nat_l0)[-5:][::-1].tolist()}",
        flush=True,
    )

    print("\n=== 3. Step-by-Step Decode Logit Parity (8 steps) ===", flush=True)
    matches = int(ref_toks[0] == nat_tok0)
    for step in range(1, 9):
        nst = eng.decode_one(ref_toks[step - 1], False)
        nat_l = eng.get_logits(0)
        nat_t = nst.next_token
        ref_l = ref_logits_list[step]
        ref_t = ref_toks[step]
        c = cos_sim(ref_l, nat_l)
        mae = float(np.mean(np.abs(ref_l - nat_l)))
        ok = (ref_t == nat_t)
        matches += int(ok)
        print(
            f"  step {step}: cos={c:.6f} mae={mae:.5f} | ref={ref_t:6d} nat={nat_t:6d} "
            f"match={ok} | native wall={nst.wall_ms:5.2f}ms gpu={nst.gpu_ms:5.2f}ms",
            flush=True,
        )

    print(f"\nExact greedy token matches (forced): {matches}/9", flush=True)

    print("\n=== 4. Pure Metal 4 C++20 Free-Running Generation (128 tokens) ===", flush=True)
    eng.generate_greedy(prompt_ids, 4, False)
    st = eng.generate_greedy(prompt_ids, 128, False)
    text = tokenizer.decode(st.output_tokens)
    print(
        f"Prefill: {st.prompt_tokens} tok in {st.prefill_ms:.1f} ms ({st.prefill_tps:.1f} tok/s)\n"
        f"Decode:  {st.generated_tokens} tok in {st.decode_ms:.1f} ms -> {st.decode_tps:.2f} tok/s "
        f"(avg GPU={st.avg_gpu_ms:.2f} ms/tok)",
        flush=True,
    )
    print(f"\n--- Generated Text Preview ---\n{text[:500]}\n------------------------------", flush=True)


if __name__ == "__main__":
    main()
