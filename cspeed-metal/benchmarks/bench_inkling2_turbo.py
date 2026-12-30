"""
Full Ablation & Speedup Benchmark for Inkling-2-Mini-MLX-3bit on Apple M5 24 GB.

Measures REAL generated tokens/second (greedy exact-distribution verification!) across every stage:
  Stage 0: Baseline Autoregressive T=1 (bf16, 8-bit attn/head, stock MLX)
  Stage 1: + Pure Metal Fused 3-bit MoE Kernels (T=1 & T=2..4)
  Stage 2: + Bundled DSpark Drafter (mtp.safetensors @ 4-bit, testing block_size=4 & 8)
  Stage 3: + Dedicated DFlash2 Drafter (Inkling-2-Mini-DFlash2 @ 4-bit, testing block_size=4 & 8)
  Stage 4: + 4-bit Re-Quantized Attention & lm_head (-934 MB/step) + fp16 fast-path + Best Drafter!
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/python")
sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/omlx")

from cspeed_metal.inkling2_turbo import (
    compress_attn_and_head_4bit,
    generate_autoregressive_greedy,
    generate_speculative_greedy,
    load_drafter_for_inkling2,
    load_inkling2_base,
    patch_pure_metal_moe,
)


def fmt_prompt(tokenizer, user_msg: str) -> str:
    messages = [{"role": "user", "content": user_msg}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return user_msg


def report(label: str, st, ref_text: str | None = None) -> None:
    match_str = ""
    if ref_text is not None:
        # Check prefix character match against exact greedy baseline
        n = min(len(ref_text), len(st.output_text))
        same = 0
        while same < n and ref_text[same] == st.output_text[same]:
            same += 1
        pct = 100.0 * same / max(1, n)
        match_str = f" | exact_match={pct:5.1f}%"
    print(
        f"  {label:<44s} | {st.decode_tps:6.1f} tok/s | "
        f"TTFT={st.ttft_ms:6.1f}ms | tok/step={st.mean_tokens_per_step:4.2f} "
        f"(acc={st.acceptance_rate:4.1f}%) | draft={st.draft_ms_total:5.0f}ms "
        f"ver={st.verify_ms_total:6.0f}ms | RAM={st.peak_gpu_gib:5.2f}GiB{match_str}",
        flush=True,
    )


def main() -> None:
    model, tokenizer, prof = load_inkling2_base()
    # Realistic coding/technical prompt where speculative drafting shines (just like real agentic use!)
    prompt = fmt_prompt(
        tokenizer,
        "Write a clean, well-commented C++20 implementation of a thread-safe LRU cache with O(1) get and put using std::list and std::unordered_map.",
    )
    max_toks = 160

    print("=" * 128)
    print(f"INKLING-2-MINI-MLX-3BIT OPTIMIZATION ABLATION ON APPLE M5 24 GB (max_tokens={max_toks})")
    print("=" * 128)

    # Warmup 16 tokens to compile base Metal shaders
    _ = generate_autoregressive_greedy(model, tokenizer, prompt, max_tokens=16)

    # Stage 0: Stock Baseline
    s0 = generate_autoregressive_greedy(model, tokenizer, prompt, max_tokens=max_toks)
    report("0. Stock Baseline (bf16, 8b attn, no draft)", s0)
    ref_text = s0.output_text

    # Stage 1: + Pure Metal Fused 3-bit MoE
    n_patched = patch_pure_metal_moe(model, enable_verify_t4=True)
    _ = generate_autoregressive_greedy(model, tokenizer, prompt, max_tokens=16)
    s1 = generate_autoregressive_greedy(model, tokenizer, prompt, max_tokens=max_toks)
    report(f"1. + Pure Metal 3-bit MoE ({n_patched} layers)", s1, ref_text)

    # Stage 2: + Bundled DSpark Drafter (mtp.safetensors @ 4-bit)
    dspark = load_drafter_for_inkling2(model, kind="dspark", draft_bits=4)
    _ = generate_speculative_greedy(model, tokenizer, dspark, prompt, max_tokens=24, num_drafts=3)
    for k in [3, 5, 7]:
        sk = generate_speculative_greedy(model, tokenizer, dspark, prompt, max_tokens=max_toks, num_drafts=k)
        report(f"2. + DSpark 4b Drafter (k={k} drafts)", sk, ref_text)
    del dspark

    # Stage 3: + Dedicated DFlash2 Drafter (Inkling-2-Mini-DFlash2 @ 4-bit)
    dflash2 = load_drafter_for_inkling2(model, kind="dflash2", draft_bits=4)
    _ = generate_speculative_greedy(model, tokenizer, dflash2, prompt, max_tokens=24, num_drafts=3)
    for k in [3, 5, 7]:
        sf = generate_speculative_greedy(model, tokenizer, dflash2, prompt, max_tokens=max_toks, num_drafts=k)
        report(f"3. + DFlash2 4b Drafter (k={k} drafts)", sf, ref_text)
    del dflash2

    # Stage 4: + 4-bit Attn & lm_head (-934 MB/step!) + float16 fast-path + Pure Metal MoE + DSpark & DFlash2!
    print("\n  [Applying 4-bit Attn + lm_head bandwidth compression + fp16 fast-path...]", flush=True)
    cinfo = compress_attn_and_head_4bit(model, cast_fp16=True, quantize_head=True)
    print(f"  [Compressed {cinfo['requantized_modules']} 8-bit modules -> 4-bit, cast {cinfo['fp16_tensors']} tensors -> fp16 in {cinfo['seconds']:.2f}s]", flush=True)

    _ = generate_autoregressive_greedy(model, tokenizer, prompt, max_tokens=16)
    s4_t1 = generate_autoregressive_greedy(model, tokenizer, prompt, max_tokens=max_toks)
    report("4a. 4b Attn/Head + fp16 + Metal MoE (T=1)", s4_t1, ref_text)

    dspark_fp16 = load_drafter_for_inkling2(model, kind="dspark", draft_bits=4)
    _ = generate_speculative_greedy(model, tokenizer, dspark_fp16, prompt, max_tokens=24, num_drafts=3)
    for k in [3, 5, 7]:
        s4_ds = generate_speculative_greedy(model, tokenizer, dspark_fp16, prompt, max_tokens=max_toks, num_drafts=k)
        report(f"4b. Full Turbo + DSpark 4b (k={k})", s4_ds, ref_text)
    del dspark_fp16

    dflash_fp16 = load_drafter_for_inkling2(model, kind="dflash2", draft_bits=4)
    _ = generate_speculative_greedy(model, tokenizer, dflash_fp16, prompt, max_tokens=24, num_drafts=3)
    for k in [3, 5, 7]:
        s4_df = generate_speculative_greedy(model, tokenizer, dflash_fp16, prompt, max_tokens=max_toks, num_drafts=k)
        report(f"4c. Full Turbo + DFlash2 4b (k={k})", s4_df, ref_text)

    print("\n--- Sample Generated Output (Full Turbo) ---")
    print(s4_df.output_text[:600])


if __name__ == "__main__":
    main()
