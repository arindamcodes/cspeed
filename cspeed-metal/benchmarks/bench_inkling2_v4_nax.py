"""
Final Apple M5 24 GB Benchmark: Inkling-2-Mini-MLX-3bit with:
  - Stage A: Stock Baseline (bf16, 8-bit attn/head, stock MLX gather_qmm, no drafter)
  - Stage B: 4-bit Attn/Head + fp16 + v4 Pure Metal 3-bit MoE (T=1, no drafter)
  - Stage C: + Apple M5 NAX Hardware Neural Accelerator Skinny QMM + v4 Pure Metal 3-bit MoE (T=1..8)
             + DFlash2 4-bit Block Drafter (k=3, 4, 5, 6, 7) — exact lossless greedy verify!
  - Stage D: Full Turbo on BOTH Coding & Technical Reasoning prompts!
"""
from __future__ import annotations

import sys
import time
import mlx.core as mx

sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/python")
sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/omlx")

from cspeed_metal.inkling2_turbo import (
    compress_attn_and_head_4bit,
    generate_autoregressive_greedy,
    generate_speculative_greedy,
    load_drafter_for_inkling2,
    load_inkling2_base,
    patch_m5_nax_projections,
    patch_pure_metal_moe,
)


def fmt_prompt(tokenizer, user_msg: str) -> str:
    messages = [{"role": "user", "content": user_msg}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return user_msg


def report(label: str, st, base_tps: float, ref_text: str | None = None) -> None:
    spd = st.decode_tps / max(1e-6, base_tps)
    match_str = ""
    if ref_text is not None:
        n = min(len(ref_text), len(st.output_text))
        same = 0
        while same < n and ref_text[same] == st.output_text[same]:
            same += 1
        match_str = f" | exact={100.0*same/max(1,n):5.1f}%"
    print(
        f"  {label:<44s} | {st.decode_tps:6.1f} tok/s ({spd:4.2f}x) | "
        f"tok/step={st.mean_tokens_per_step:4.2f} (acc={st.acceptance_rate:4.1f}%) | "
        f"draft={st.draft_ms_total:4.0f}ms ver={st.verify_ms_total:5.0f}ms | "
        f"RAM={st.peak_gpu_gib:5.2f}GiB{match_str}",
        flush=True,
    )


def main() -> None:
    model, tokenizer, _ = load_inkling2_base()
    prompt_code = fmt_prompt(
        tokenizer,
        "Write a clean, well-commented C++20 implementation of a thread-safe LRU cache with O(1) get and put using std::list and std::unordered_map.",
    )
    prompt_metal = fmt_prompt(
        tokenizer,
        "Write a complete Metal Shading Language compute kernel for tiled FP16 matrix multiplication using simdgroup_half8x8 and explain the memory layout.",
    )
    max_toks = 160

    print("=" * 134)
    print(f"CSPEED-METAL v4 + APPLE M5 NAX + DFLASH2 BENCHMARK (Inkling-2-Mini-MLX-3bit, max_tokens={max_toks})")
    print("=" * 134)

    # 1. Stock Baseline (bf16, 8-bit attn/head, no drafter)
    _ = generate_autoregressive_greedy(model, tokenizer, prompt_code, max_tokens=16)
    s0 = generate_autoregressive_greedy(model, tokenizer, prompt_code, max_tokens=max_toks)
    base_tps = s0.decode_tps
    report("A. Stock Baseline (bf16, 8b attn, no draft)", s0, base_tps)

    # 2. Apply Full Hardware Stack: 4-bit Attn/Head + fp16 + v4 Pure Metal 3-bit MoE + M5 NAX Skinny QMM
    cinfo = compress_attn_and_head_4bit(model, cast_fp16=True, quantize_head=True)
    n_moe = patch_pure_metal_moe(model, enable_verify_up_to=8)
    n_nax = patch_m5_nax_projections(model, min_rows=2, max_rows=16)
    print(
        f"  [Stack Active: {cinfo['requantized_modules']}x 4-bit attn/head, fp16, "
        f"{n_moe}x v4 Pure Metal 3-bit MoE (T=1..8), {n_nax}x M5 NAX Skinny QMM]",
        flush=True,
    )

    # Warmup T=1 + reference greedy output of the 4-bit+fp16+v4 model
    _ = generate_autoregressive_greedy(model, tokenizer, prompt_code, max_tokens=16)
    s_t1 = generate_autoregressive_greedy(model, tokenizer, prompt_code, max_tokens=max_toks)
    report("B. Turbo T=1 (4b attn+fp16+v4 Metal MoE)", s_t1, base_tps)
    turbo_ref_code = s_t1.output_text

    # 3. Load DFlash2 4-bit Block Drafter (matched to fp16!) & sweep draft depth k=3..7
    dflash2 = load_drafter_for_inkling2(model, kind="dflash2", draft_bits=4)
    _ = generate_speculative_greedy(model, tokenizer, dflash2, prompt_code, max_tokens=24, num_drafts=3)
    best_k, best_tps = 3, 0.0
    for k in [3, 4, 5, 6, 7]:
        st = generate_speculative_greedy(model, tokenizer, dflash2, prompt_code, max_tokens=max_toks, num_drafts=k)
        report(f"C. Turbo v4 + M5 NAX + DFlash2 (k={k})", st, base_tps, turbo_ref_code)
        if st.decode_tps > best_tps:
            best_tps, best_k = st.decode_tps, k

    # 4. Verify on Second Prompt (Metal Shader Codegen, 256 tokens!)
    print(f"\n  --- Extended 256-Token Codegen Verification (Best k={best_k}) ---", flush=True)
    s_m_base = generate_autoregressive_greedy(model, tokenizer, prompt_metal, max_tokens=256)
    report("D1. Turbo T=1 (Metal Shader, 256 tok)", s_m_base, base_tps)
    s_m_spec = generate_speculative_greedy(model, tokenizer, dflash2, prompt_metal, max_tokens=256, num_drafts=best_k)
    report(f"D2. Turbo v4+NAX+DFlash2 (k={best_k}, 256 tok)", s_m_spec, base_tps, s_m_base.output_text)

    print(f"\n  Peak Speedup vs Stock Baseline ({base_tps:.1f} tok/s): {max(best_tps, s_m_spec.decode_tps)/base_tps:.2f}x "
          f"({max(best_tps, s_m_spec.decode_tps):.1f} tok/s)!")


if __name__ == "__main__":
    main()
