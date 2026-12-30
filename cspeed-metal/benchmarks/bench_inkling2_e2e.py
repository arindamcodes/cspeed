"""
End-to-End Inkling-2-Mini-MLX-3bit (26.4B Looped MoE) Benchmark on Apple M5 24 GB.

Exercises the full hybrid stack:
  - Apple M5 Unified Memory tuning (`mx.set_wired_limit` -> 17.05 GiB pinned)
  - oMLX v0.8.9 Inkling-2-Mini looped MoE Metal kernels + native MLX 0.33.0 (macOS 26 Metal 4)
  - cspeed-metal C++20 Modular MAX PagedKVCacheManager + CascadePlanner telemetry
  - Real prefill (tok/s), TTFT, decode (tok/s), peak unified memory, and batched multi-user throughput!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import cspeed_metal as cm
from cspeed_metal.omlx_bridge import (
    CSpeedMetalPrefixCoordinator,
    DEFAULT_MODEL_DIR,
    configure_m5_unified_memory,
    register_omlx_inkling2_patches,
)


def main() -> None:
    prof = configure_m5_unified_memory()
    patched = register_omlx_inkling2_patches()
    print(f"=== Inkling-2-Mini-MLX-3bit E2E Benchmark on Apple M5 24 GB ===")
    print(f"    M5 Memory Profile : {prof.total_memory_gb:.1f} GB total | {prof.working_set_gb:.2f} GB working set | wired={prof.wired_limit_gb:.2f} GB")
    print(f"    oMLX v0.8.9 Patch : {patched}")
    print(f"    Model Path        : {DEFAULT_MODEL_DIR}")

    import json
    import mlx_lm
    from omlx.patches.inkling2.loader import is_mlx_vlm_quantization, mlx_vlm_quantization
    from omlx.patches.inkling2.model import ModelArgs

    cfg = json.loads((DEFAULT_MODEL_DIR / "config.json").read_text())
    model_cfg_override = None
    if isinstance(cfg.get("quantization"), dict) and is_mlx_vlm_quantization(cfg["quantization"]):
        text_args = ModelArgs.from_dict(cfg).text
        model_cfg_override = {"quantization": mlx_vlm_quantization(cfg["quantization"], text_args)}

    t_load0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(DEFAULT_MODEL_DIR), model_config=model_cfg_override)
    t_load = time.perf_counter() - t_load0
    active_gb = mx.get_active_memory() / (1024**3)
    peak_gb = mx.get_peak_memory() / (1024**3)
    print(f"    Model Loaded      : {t_load:.2f}s | Active GPU RAM={active_gb:.2f} GiB | Peak={peak_gb:.2f} GiB")

    # Wire Modular MAX PagedKVCacheManager coordinator for prefix-hit & cascade telemetry
    coord = CSpeedMetalPrefixCoordinator(num_blocks=prof.recommended_paged_blocks, gqa_ratio=3)

    prompts = [
        "Explain how PagedAttention and Radix Trie prefix caching accelerate concurrent LLM inference in 4 concise technical bullets.",
        "Write a concise Metal Shading Language kernel signature for a 32-lane SIMD-group reduction using simd_sum.",
    ]

    for idx, prompt in enumerate(prompts):
        messages = [{"role": "user", "content": prompt}]
        if hasattr(tokenizer, "apply_chat_template"):
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            rendered = prompt
        tok_ids = tokenizer.encode(rendered)
        sid, match, _ = coord.admit_request(tok_ids)

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        first_tok_time = None
        gen_tokens = 0
        text_parts = []
        prompt_tps = 0.0
        gen_tps = 0.0

        for resp in mlx_lm.stream_generate(model, tokenizer, prompt=rendered, max_tokens=128):
            if first_tok_time is None:
                first_tok_time = time.perf_counter() - t0
            gen_tokens += 1
            text_parts.append(resp.text)
            prompt_tps = getattr(resp, "prompt_tps", prompt_tps)
            gen_tps = getattr(resp, "generation_tps", gen_tps)

        wall = time.perf_counter() - t0
        peak_run_gb = mx.get_peak_memory() / (1024**3)
        coord.release(sid)

        print(f"\n--- Run {idx + 1} (prompt={len(tok_ids)} toks, gen={gen_tokens} toks) ---")
        print(f"    TTFT          : {(first_tok_time or 0.0)*1000:.1f} ms")
        print(f"    Prefill Speed : {prompt_tps:.1f} tok/s")
        print(f"    Decode Speed  : {gen_tps:.1f} tok/s  (wall={wall:.2f}s)")
        print(f"    Peak GPU RAM  : {peak_run_gb:.2f} GiB / {prof.working_set_gb:.2f} GiB working set")
        preview = "".join(text_parts).strip().replace("\n", " ")[:220]
        print(f"    Output Preview: {preview}...")

    print(f"\n[cspeed-metal telemetry] {coord.telemetry()['summary']}")


if __name__ == "__main__":
    main()
