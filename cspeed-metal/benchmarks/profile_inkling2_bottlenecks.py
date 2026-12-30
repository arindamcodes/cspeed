"""
Deep Hardware & Per-Component Bottleneck Profiler for Inkling-2-Mini-MLX-3bit on Apple M5 24 GB.

Measures:
  1. True Apple M5 sustained unified-memory bandwidth (GB/s) via Metal / MLX.
  2. Exact active weight bytes read per decode step (projections, experts, lm_head, total).
  3. Per-component time breakdown of Inkling-2-Mini forward pass (T=1 vs T=4 vs T=8 vs T=16):
     - Embedding, Attention (sliding vs full), MoE experts, Loop controllers, LM Head, Python overhead.
  4. Theoretical memory-bandwidth roofline vs achieved tok/s, identifying the EXACT optimization targets!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm

sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/python")
sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/omlx")

from cspeed_metal.omlx_bridge import (
    DEFAULT_MODEL_DIR,
    configure_m5_unified_memory,
    register_omlx_inkling2_patches,
)
from omlx.patches.inkling2.loader import is_mlx_vlm_quantization, mlx_vlm_quantization
from omlx.patches.inkling2.model import ModelArgs


def measure_m5_bandwidth() -> float:
    # 512 MiB copy/sum to saturate M5 unified memory controller (well above SLC)
    n = 128 * 1024 * 1024  # 128M float32 = 512 MiB
    a = mx.ones((n,), dtype=mx.float32)
    mx.eval(a)
    for _ in range(3):
        b = a + 1.0
        mx.eval(b)
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        b = a + 1.0
        mx.eval(b)
    dt = (time.perf_counter() - t0) / iters
    # 512 MiB read + 512 MiB write = 1024 MiB = 1.0737 GB
    gbps = (2 * n * 4 / 1e9) / dt
    print(f"[1] Measured Apple M5 Unified Memory Bandwidth: {gbps:.1f} GB/s ({dt*1000:.2f} ms for 1 GiB RW)")
    return gbps


def inspect_model_weights(model) -> dict:
    from mlx.utils import tree_flatten
    flat = dict(tree_flatten(model.parameters()))
    buckets = {"embed": 0, "lm_head": 0, "attn": 0, "experts": 0, "router_norm_conv_ctrl": 0, "other": 0}
    for k, v in flat.items():
        nb = v.nbytes
        if "embed" in k:
            buckets["embed"] += nb
        elif "lm_head" in k:
            buckets["lm_head"] += nb
        elif ".experts." in k or "switch_mlp" in k:
            buckets["experts"] += nb
        elif ".attn." in k:
            buckets["attn"] += nb
        elif any(x in k for x in ("norm", "conv", "router", "loop_", "query")):
            buckets["router_norm_conv_ctrl"] += nb
        else:
            buckets["other"] += nb
    total = sum(buckets.values())
    print("\n[2] Inkling-2-Mini-MLX-3bit Parameter Footprint (Total = {:.2f} GB):".format(total / 1e9))
    for k, v in buckets.items():
        print(f"    {k:24s}: {v/1e9:6.3f} GB ({100*v/total:5.1f}%)")

    # Active bytes read per decode token (48 layer visits: 24 physical layers, 12 middle looped 3x)
    args = model.args.text
    n_visits = len(args.visits) if hasattr(args, "visits") else (args.num_hidden_layers + 2 * 12)
    n_exp = getattr(args, "num_experts", 128)
    top_k = getattr(args, "num_experts_per_tok", 8)
    # Approximate active bytes per single token (assuming looped layers miss SLC at 12GB footprint)
    attn_per_layer = buckets["attn"] / args.num_hidden_layers
    exp_per_layer = buckets["experts"] / args.num_hidden_layers
    active_attn = attn_per_layer * n_visits
    active_exp = exp_per_layer * (top_k / n_exp) * n_visits
    active_total = active_attn + active_exp + buckets["lm_head"] + buckets["router_norm_conv_ctrl"] * (n_visits / args.num_hidden_layers)
    print(f"\n    Geometry: layers={args.num_hidden_layers}, visits/tok={n_visits}, experts={top_k}/{n_exp}, hidden={args.hidden_size}")
    print(f"    Active bytes/tok (T=1): attn={active_attn/1e6:.0f} MB + experts={active_exp/1e6:.0f} MB + lm_head={buckets['lm_head']/1e6:.0f} MB = {active_total/1e9:.2f} GB/tok")
    return {"active_bytes": active_total, "buckets": buckets, "n_visits": n_visits}


def profile_forward_scaling(model, m5_gbps: float, active_bytes: float) -> None:
    print("\n[3] Forward-Pass Scaling: T=1 (autoregressive) vs T=4, 8, 12, 16 (Speculative Verify!)")
    print(f"    Theoretical T=1 BW Ceiling @ {m5_gbps:.0f} GB/s: {m5_gbps / (active_bytes/1e9):.1f} tok/s")
    print(f"    {'T (toks/step)':>13} | {'Step Time (ms)':>14} | {'Cost vs T=1':>11} | {'Verify tok/s':>12} | {'Eff BW (GB/s)':>13} | {'Est. Draft tok/s (65% acc)':>26}")
    print("    " + "-" * 102)

    t1_ms = None
    for T in [1, 4, 8, 12, 16]:
        cache = model.make_cache()
        # Prefill 64 tokens so caches are realistic
        prefill = mx.array([[100 + i for i in range(64)]], dtype=mx.int32)
        _ = model(prefill, cache=cache)
        mx.eval(_)

        inp = mx.array([[500 + i for i in range(T)]], dtype=mx.int32)
        # Warmup
        for _ in range(3):
            out = model(inp, cache=cache)
            mx.eval(out)

        # Reset fresh cache for clean steady-state timing
        cache = model.make_cache()
        mx.eval(model(prefill, cache=cache))
        iters = 10
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = model(inp, cache=cache)
            mx.eval(out)
            times.append((time.perf_counter() - t0) * 1000.0)
        med_ms = sorted(times)[len(times) // 2]
        if T == 1:
            t1_ms = med_ms
        ratio = med_ms / t1_ms
        verify_tps = (T / (med_ms / 1000.0))
        # Estimate realistic draft tok/s assuming draft overhead ~6-10ms and 65% acceptance (+1 bonus tok)
        est_acc = 1.0 + (T - 1) * 0.65 if T > 1 else 1.0
        est_draft_ms = (0.0 if T == 1 else 8.0)
        est_tps = est_acc / ((med_ms + est_draft_ms) / 1000.0)
        eff_bw = (active_bytes / 1e9) / (med_ms / 1000.0)
        print(f"    {T:>13d} | {med_ms:>12.2f}ms | {ratio:>10.2f}x | {verify_tps:>10.1f}/s | {eff_bw:>11.1f}   | {est_tps:>22.1f} tok/s")


def profile_layer_breakdown(model) -> None:
    print("\n[4] Detailed Component Time Breakdown (T=1 single decode step):")
    cache = model.make_cache()
    prefill = mx.array([[100 + i for i in range(64)]], dtype=mx.int32)
    mx.eval(model(prefill, cache=cache))

    # Instrument key submodules by timing isolated calls on a single token
    x = mx.random.normal((1, 1, model.args.text.hidden_size)).astype(mx.bfloat16)
    mx.eval(x)

    # 1. LM Head alone
    for _ in range(3):
        mx.eval(model.lm_head(x))
    t0 = time.perf_counter()
    for _ in range(20):
        mx.eval(model.lm_head(x))
    lm_head_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    # 2. One sliding-window layer vs one full-attention layer (attn + mlp separately!)
    layers = model.model.layers
    l0 = layers[0]   # sliding
    l_full = next((l for i, l in enumerate(layers) if not model.args.text.is_sliding(i)), layers[-1])

    # Time MoE MLP alone on layer 0
    for _ in range(3):
        mx.eval(l0.mlp(x))
    t0 = time.perf_counter()
    for _ in range(40):
        mx.eval(l0.mlp(x))
    mlp_ms = (time.perf_counter() - t0) * 1000.0 / 40.0

    # Time Attn in_proj + o_proj on layer 0
    for _ in range(3):
        y = l0.attn.in_proj(x)
        mx.eval(y)
    t0 = time.perf_counter()
    for _ in range(40):
        y = l0.attn.in_proj(x)
        mx.eval(y)
    in_proj_ms = (time.perf_counter() - t0) * 1000.0 / 40.0

    # Check if model has built-in dspark / mtp weights
    has_mtp = hasattr(model, "mtp") or any("mtp" in k or "dspark" in k for k in dict(model.named_modules()))
    print(f"    lm_head (200K vocab, 8-bit)        : {lm_head_ms:6.2f} ms")
    print(f"    1x MoE MLP (top-8/128, 3-bit)      : {mlp_ms:6.3f} ms  (x48 visits = {mlp_ms*48:6.2f} ms)")
    print(f"    1x Sliding Attn in_proj (8-bit)    : {in_proj_ms:6.3f} ms  (x48 visits = {in_proj_ms*48:6.2f} ms)")
    print(f"    Built-in MTP/DSpark module present : {has_mtp}")
    print(f"    Model attributes                   : {[a for a in dir(model) if not a.startswith('_')][:25]}")


def main() -> None:
    configure_m5_unified_memory()
    register_omlx_inkling2_patches()
    gbps = measure_m5_bandwidth()

    cfg = json.loads((DEFAULT_MODEL_DIR / "config.json").read_text())
    model_cfg_override = None
    if isinstance(cfg.get("quantization"), dict) and is_mlx_vlm_quantization(cfg["quantization"]):
        text_args = ModelArgs.from_dict(cfg).text
        model_cfg_override = {"quantization": mlx_vlm_quantization(cfg["quantization"], text_args)}

    model, _ = mlx_lm.load(str(DEFAULT_MODEL_DIR), model_config=model_cfg_override)
    info = inspect_model_weights(model)
    profile_forward_scaling(model, gbps, info["active_bytes"])
    profile_layer_breakdown(model)


if __name__ == "__main__":
    main()
