#!/usr/bin/env python3
"""Offline Zero-Copy Weight Packer for cspeed-metal-native (Apple M5 Metal 4).

Converts VisualInference/Inkling-2-Mini-MLX-3bit into a single 16 KiB
page-aligned binary pack (`.cspeed`) with 256-byte aligned tensors so the
C++20 Metal 4 engine can `mmap()` it directly into Unified Memory via
`[MTLDevice newBufferWithBytesNoCopy:]` (<50 ms cold load, 0 extra RAM copies).

Features:
  - Preserves exact Inkling-2-Mini 3-bit affine MoE experts (`gs=64`), converting
    scales/biases to FP16 for direct half4 register math on M5 (or optional 2-bit
    re-quantization via `--expert-bits 2`).
  - Re-quantizes attention projections (`in_proj`/`q_proj`/`k_proj`/`v_proj`/`o_proj`)
    and `lm_head` to 4-bit affine (`gs=64`, FP16 scales/biases) by default
    (configurable `--attn-bits 4|8`, `--head-bits 4|8`) for 2x lower decode traffic.
  - Pre-transposes loop controllers (`loop_down`, `loop_gain_forget`) into BF16
    cache-friendly layouts `[4, 2, 64, 2304]` and `[4, 2304, 2, 64]`.
  - Pre-stacks full-layer attention norms `[3, 2304]` in FP32.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Ensure omlx & cspeed_metal are importable without modifying omlx
sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal/python")
sys.path.insert(0, "/Users/arindamsarkarcogitx/Desktop/local_model_exps/omlx")
from cspeed_metal.omlx_bridge import register_omlx_inkling2_patches
register_omlx_inkling2_patches()
from mlx_lm import load as mlx_lm_load
from omlx.patches.inkling2.loader import mlx_vlm_quantization
from omlx.patches.inkling2.model import ModelArgs

MAGIC = b"CSPDM5V1"
HEADER_SIZE = 256 * 1024  # 256 KiB header (16 KiB aligned, plenty for manifest JSON)
TENSOR_ALIGN = 256
PAGE_ALIGN = 16384


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _to_numpy_bytes(arr: mx.array, target_dtype: str) -> tuple[bytes, list[int], str]:
    """Convert an MLX array to raw contiguous bytes + shape + canonical dtype string."""
    if target_dtype == "fp32":
        a = mx.contiguous(arr.astype(mx.float32))
        mx.eval(a)
        np_arr = np.array(a, copy=False)
        return np_arr.tobytes(), list(np_arr.shape), "fp32"
    elif target_dtype == "fp16":
        a = mx.contiguous(arr.astype(mx.float16))
        mx.eval(a)
        np_arr = np.array(a, copy=False)
        return np_arr.tobytes(), list(np_arr.shape), "fp16"
    elif target_dtype == "bf16_u16":
        a = mx.contiguous(arr.astype(mx.bfloat16)).view(mx.uint16)
        mx.eval(a)
        np_arr = np.array(a, copy=False)
        return np_arr.tobytes(), list(np_arr.shape), "bf16"
    elif target_dtype == "u32":
        a = mx.contiguous(arr.astype(mx.uint32))
        mx.eval(a)
        np_arr = np.array(a, copy=False)
        return np_arr.tobytes(), list(np_arr.shape), "u32"
    else:
        raise ValueError(f"Unknown target_dtype: {target_dtype}")


def _requant_linear(mod: nn.Module, bits: int, group_size: int = 64):
    """Return (weight_u32, scales_fp16, biases_fp16) for a Linear or QuantizedLinear."""
    if isinstance(mod, nn.QuantizedLinear):
        if mod.bits == bits and mod.group_size == group_size and mod.mode == "affine":
            w = mod.weight
            s = mod.scales.astype(mx.float16)
            b = mod.biases.astype(mx.float16)
            mx.eval(w, s, b)
            return w, s, b
        w_fp = mx.dequantize(
            mod.weight,
            mod.scales,
            mod.biases,
            group_size=mod.group_size,
            bits=mod.bits,
            mode=mod.mode,
        ).astype(mx.float16)
    else:
        w_fp = mod.weight.astype(mx.float16)
    wq, sc, bi = mx.quantize(w_fp, group_size=group_size, bits=bits, mode="affine")
    sc = sc.astype(mx.float16)
    bi = bi.astype(mx.float16)
    mx.eval(wq, sc, bi)
    del w_fp
    return wq, sc, bi


def _requant_expert_proj(proj, bits: int, group_size: int = 64):
    """Return (weight_u32, scales_fp16, biases_fp16) for an Inkling2 ExpertProj."""
    if proj.bits == bits and proj.group_size == group_size and proj.mode == "affine":
        w = proj.weight
        s = proj.scales.astype(mx.float16)
        b = proj.biases.astype(mx.float16)
        mx.eval(w, s, b)
        return w, s, b
    # Re-quantize expert-by-expert in chunks of 16 to keep peak RAM tiny
    n_exp = proj.weight.shape[0]
    w_chunks, s_chunks, b_chunks = [], [], []
    for start in range(0, n_exp, 16):
        end = min(start + 16, n_exp)
        wf = mx.dequantize(
            proj.weight[start:end],
            proj.scales[start:end],
            proj.biases[start:end],
            group_size=proj.group_size,
            bits=proj.bits,
            mode=proj.mode,
        ).astype(mx.float16)
        wq, sc, bi = mx.quantize(wf, group_size=group_size, bits=bits, mode="affine")
        sc = sc.astype(mx.float16)
        bi = bi.astype(mx.float16)
        mx.eval(wq, sc, bi)
        w_chunks.append(wq)
        s_chunks.append(sc)
        b_chunks.append(bi)
        del wf
    w = mx.concatenate(w_chunks, axis=0)
    s = mx.concatenate(s_chunks, axis=0)
    b = mx.concatenate(b_chunks, axis=0)
    mx.eval(w, s, b)
    return w, s, b


class PackWriter:
    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.out_path, "wb")
        # Reserve HEADER_SIZE at start of file
        self.f.write(b"\x00" * HEADER_SIZE)
        self.offset = HEADER_SIZE
        self.manifest: dict[str, dict] = {}

    def write_tensor(self, name: str, arr: mx.array, target_dtype: str):
        raw, shape, dtype = _to_numpy_bytes(arr, target_dtype)
        aligned_off = _align_up(self.offset, TENSOR_ALIGN)
        if aligned_off > self.offset:
            self.f.write(b"\x00" * (aligned_off - self.offset))
            self.offset = aligned_off
        self.f.write(raw)
        self.manifest[name] = {
            "offset": self.offset,
            "nbytes": len(raw),
            "dtype": dtype,
            "shape": shape,
        }
        self.offset += len(raw)

    def write_qlinear(self, prefix: str, mod: nn.Module, bits: int, group_size: int = 64):
        w, s, b = _requant_linear(mod, bits=bits, group_size=group_size)
        self.write_tensor(f"{prefix}.weight", w, "u32")
        self.write_tensor(f"{prefix}.scales", s, "fp16")
        self.write_tensor(f"{prefix}.biases", b, "fp16")
        del w, s, b

    def finalize(self, config: dict):
        # Pad file to 16 KiB page boundary so mmap + newBufferWithBytesNoCopy succeeds
        total_size = _align_up(self.offset, PAGE_ALIGN)
        if total_size > self.offset:
            self.f.write(b"\x00" * (total_size - self.offset))
            self.offset = total_size

        meta = {
            "version": 1,
            "config": config,
            "tensors": self.manifest,
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        prefix = struct.pack("<8sIIQ", MAGIC, 1, len(meta_bytes), total_size)
        if len(prefix) + len(meta_bytes) > HEADER_SIZE:
            raise RuntimeError(
                f"Header overflow: {len(prefix) + len(meta_bytes)} > {HEADER_SIZE}"
            )
        self.f.seek(0)
        self.f.write(prefix)
        self.f.write(meta_bytes)
        self.f.flush()
        self.f.close()
        return total_size


def main():
    parser = argparse.ArgumentParser(description="Pack Inkling-2-Mini to .cspeed-m5 format")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/Inkling-2-Mini-MLX-3bit"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/inkling2-mini-m5-q4e3.cspeed"),
    )
    parser.add_argument("--attn-bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--head-bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--embed-bits", type=int, default=8, choices=[4, 8])
    parser.add_argument("--expert-bits", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[pack] Loading {args.model_dir} ...")
    with open(args.model_dir / "config.json") as f:
        cfg_raw = json.load(f)
    ma = ModelArgs.from_dict(cfg_raw)
    quant_cfg = mlx_vlm_quantization(cfg_raw["quantization"], ma.text)
    model, _ = mlx_lm_load(
        str(args.model_dir),
        model_config={"quantization": quant_cfg},
    )
    t_load = time.perf_counter() - t0
    print(f"[pack] Loaded MLX model in {t_load:.2f}s. Packing -> {args.out} ...")

    t_args = ma.text
    gs = args.group_size
    writer = PackWriter(args.out)

    # Global tensors
    print("[pack] Writing global tensors (embed, norms, final_input, lm_head)...")
    emb = model.model.embed
    if isinstance(emb, nn.QuantizedEmbedding):
        if emb.bits == args.embed_bits and emb.group_size == gs:
            writer.write_tensor("embed.weight", emb.weight, "u32")
            writer.write_tensor("embed.scales", emb.scales, "fp16")
            writer.write_tensor("embed.biases", emb.biases, "fp16")
        else:
            ef = mx.dequantize(emb.weight, emb.scales, emb.biases, group_size=emb.group_size, bits=emb.bits, mode=emb.mode).astype(mx.float16)
            wq, sc, bi = mx.quantize(ef, group_size=gs, bits=args.embed_bits, mode="affine")
            writer.write_tensor("embed.weight", wq, "u32")
            writer.write_tensor("embed.scales", sc, "fp16")
            writer.write_tensor("embed.biases", bi, "fp16")
            del ef, wq, sc, bi
    else:
        wq, sc, bi = mx.quantize(emb.weight.astype(mx.float16), group_size=gs, bits=args.embed_bits, mode="affine")
        writer.write_tensor("embed.weight", wq, "u32")
        writer.write_tensor("embed.scales", sc, "fp16")
        writer.write_tensor("embed.biases", bi, "fp16")
        del wq, sc, bi

    writer.write_tensor("embed_norm.weight", model.model.embed_norm.weight, "fp32")
    writer.write_tensor("final_input.query", model.model.final_input.query, "fp32")
    writer.write_tensor("norm.weight", model.model.norm.weight, "fp32")
    writer.write_qlinear("lm_head", model.lm_head, bits=args.head_bits, group_size=gs)
    mx.clear_cache()

    # Layers 0..23
    sliding_mask = []
    for li, layer in enumerate(model.model.layers):
        p = f"L{li}"
        sliding = bool(layer.sliding)
        sliding_mask.append(int(sliding))
        if li > 0:
            writer.write_tensor(f"{p}.attn_input.query", layer.attn_input.query, "fp32")
        writer.write_tensor(f"{p}.mlp_input.query", layer.mlp_input.query, "fp32")

        if sliding:
            writer.write_tensor(f"{p}.attn_norm.weight", layer.attn_norm.weight[None, :], "fp32")
        else:
            stacked_norm = mx.stack(
                [
                    layer.q_input_norm.weight.astype(mx.float32),
                    layer.k_input_norm.weight.astype(mx.float32),
                    layer.v_input_norm.weight.astype(mx.float32),
                ],
                axis=0,
            )
            writer.write_tensor(f"{p}.attn_norm.weight", stacked_norm, "fp32")
            del stacked_norm

        writer.write_tensor(f"{p}.mlp_norm.weight", layer.mlp_norm.weight, "fp32")
        writer.write_tensor(f"{p}.attn_conv", layer.attn_conv, "fp32")
        writer.write_tensor(f"{p}.mlp_conv", layer.mlp_conv, "fp32")

        # Loop controllers for core layers [6..17]
        if li in t_args.loop_core:
            writer.write_tensor(f"{p}.loop_message.query", layer.loop_message.query, "fp32")
            # loop_down: [4, 2, H, R] -> transpose to [4, 2, R, H] in bf16
            down_t = mx.contiguous(layer.loop_down.astype(mx.bfloat16).transpose(0, 1, 3, 2))
            # loop_gain_forget: [4, R, 2*H] -> reshape [4, R, 2, H] -> transpose to [4, H, 2, R] in bf16
            rank = layer.loop_down.shape[3]
            hdim = layer.loop_down.shape[2]
            gf_t = mx.contiguous(
                layer.loop_gain_forget.astype(mx.bfloat16)
                .reshape(4, rank, 2, hdim)
                .transpose(0, 3, 2, 1)
            )
            writer.write_tensor(f"{p}.loop_down_t", down_t, "bf16_u16")
            writer.write_tensor(f"{p}.loop_gf_t", gf_t, "bf16_u16")
            del down_t, gf_t

        # Attention projections & convs
        attn = layer.attn
        if sliding:
            writer.write_qlinear(f"{p}.attn.in_proj", attn.in_proj, bits=args.attn_bits, group_size=gs)
            writer.write_tensor(f"{p}.attn.k_conv", attn.k_conv, "fp32")
            writer.write_tensor(f"{p}.attn.v_conv", attn.v_conv, "fp32")
        else:
            writer.write_qlinear(f"{p}.attn.q_proj", attn.q_proj, bits=args.attn_bits, group_size=gs)
            writer.write_qlinear(f"{p}.attn.k_proj", attn.k_proj, bits=args.attn_bits, group_size=gs)
            writer.write_qlinear(f"{p}.attn.v_proj", attn.v_proj, bits=args.attn_bits, group_size=gs)
            writer.write_tensor(f"{p}.attn.k_static", attn.k_static, "fp32")
            writer.write_tensor(f"{p}.attn.v_static", attn.v_static, "fp32")

        writer.write_qlinear(f"{p}.attn.o_proj", attn.o_proj, bits=args.attn_bits, group_size=gs)
        writer.write_tensor(f"{p}.attn.q_scale", attn.q_scale, "fp32")
        writer.write_tensor(f"{p}.attn.r_scale", attn.r_scale, "fp32")
        writer.write_tensor(f"{p}.attn.rel_proj", attn.rel_proj, "fp16")

        # Router + MoE experts
        writer.write_tensor(f"{p}.mlp.router_weight", layer.mlp.router_weight, "fp32")
        writer.write_tensor(f"{p}.mlp.router_bias", layer.mlp.router_bias, "fp32")

        w13, s13, b13 = _requant_expert_proj(layer.mlp.experts.w13, bits=args.expert_bits, group_size=gs)
        writer.write_tensor(f"{p}.mlp.w13.weight", w13, "u32")
        writer.write_tensor(f"{p}.mlp.w13.scales", s13, "fp16")
        writer.write_tensor(f"{p}.mlp.w13.biases", b13, "fp16")
        del w13, s13, b13

        w2, s2, b2 = _requant_expert_proj(layer.mlp.experts.w2, bits=args.expert_bits, group_size=gs)
        writer.write_tensor(f"{p}.mlp.w2.weight", w2, "u32")
        writer.write_tensor(f"{p}.mlp.w2.scales", s2, "fp16")
        writer.write_tensor(f"{p}.mlp.w2.biases", b2, "fp16")
        del w2, s2, b2

        if (li + 1) % 6 == 0 or li == 23:
            gc.collect()
            mx.clear_cache()
            print(f"[pack] Packed layer {li + 1}/24 ({writer.offset / (1024**3):.2f} GiB written)")

    config = {
        "hidden_size": int(t_args.hidden_size),
        "num_hidden_layers": int(t_args.num_hidden_layers),
        "vocab_size": int(t_args.vocab_size),
        "unpadded_vocab_size": int(t_args.unpadded_vocab_size),
        "eos_token_id": int(cfg_raw.get("eos_token_id", 200006)),
        "num_attention_heads": int(t_args.num_attention_heads),
        "num_key_value_heads": int(t_args.num_key_value_heads),
        "head_dim": int(t_args.head_dim),
        "sliding_window_size": int(t_args.sliding_window_size),
        "d_rel": int(t_args.d_rel),
        "rel_extent": int(t_args.rel_extent),
        "sconv_kernel_size": int(t_args.sconv_kernel_size),
        "rms_norm_eps": float(t_args.rms_norm_eps),
        "qk_l2_clip_threshold": float(t_args.qk_l2_clip_threshold),
        "rel_l2_clip_threshold": float(t_args.rel_l2_clip_threshold),
        "log_scaling_n_floor": float(t_args.log_scaling_n_floor),
        "log_scaling_alpha": float(t_args.log_scaling_alpha),
        "n_routed_experts": int(t_args.n_routed_experts),
        "num_experts_per_tok": int(t_args.num_experts_per_tok),
        "intermediate_size": int(t_args.intermediate_size),
        "mlp_gate_softcap": float(t_args.mlp_gate_softcap),
        "mlp_up_softcap": float(t_args.mlp_up_softcap),
        "route_scale": float(t_args.route_scale),
        "final_logit_softcapping": float(t_args.final_logit_softcapping),
        "n_layers_per_attn_res_block": int(t_args.n_layers_per_attn_res_block),
        "loop_start": int(t_args.loop_core.start),
        "loop_end": int(t_args.loop_core.stop),
        "num_passes": int(t_args.loop_config["num_passes"]),
        "gate_rank": int(t_args.loop_config["gate_rank"]),
        "sliding_mask": sliding_mask,
        "attn_bits": int(args.attn_bits),
        "head_bits": int(args.head_bits),
        "embed_bits": int(args.embed_bits),
        "expert_bits": int(args.expert_bits),
        "group_size": int(gs),
        "schedule": [[int(idx), int(lp)] for idx, lp in model.model._schedule],
    }
    total_size = writer.finalize(config)
    elapsed = time.perf_counter() - t0
    print(
        f"[pack] DONE in {elapsed:.2f}s! File: {args.out} "
        f"({total_size / (1024**3):.3f} GiB, {len(writer.manifest)} tensors, "
        f"16 KiB aligned = {total_size % PAGE_ALIGN == 0})"
    )


if __name__ == "__main__":
    main()
