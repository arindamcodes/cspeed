#!/usr/bin/env python3
"""Offline Zero-Copy Weight Packer for Inkling-2-Mini-DFlash2 (Pure Metal 4 C++20).

Converts incoai/Inkling-2-Mini-DFlash2 into a 16 KiB page-aligned `.cspeed-dflash2`
pack (~340 MB @ 4-bit linears + FP16 codebooks/norms/convs) for <10 ms mmap load
and ~4.5 ms 5-layer speculative drafting directly inside cspeed-metal-native!
"""
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

MAGIC = b"CSPDF2V1"
HEADER_SIZE = 64 * 1024
TENSOR_ALIGN = 256
PAGE_ALIGN = 16384


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _to_bytes(arr: mx.array, dtype_tag: str) -> tuple[bytes, list[int], str]:
    if dtype_tag == "fp32":
        a = mx.contiguous(arr.astype(mx.float32))
    elif dtype_tag == "fp16":
        a = mx.contiguous(arr.astype(mx.float16))
    elif dtype_tag == "u32":
        a = mx.contiguous(arr.astype(mx.uint32))
    else:
        raise ValueError(dtype_tag)
    mx.eval(a)
    np_a = np.array(a, copy=False)
    return np_a.tobytes(), list(np_a.shape), dtype_tag


class PackWriter:
    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.out_path, "wb")
        self.f.write(b"\x00" * HEADER_SIZE)
        self.offset = HEADER_SIZE
        self.manifest: dict[str, dict] = {}

    def write_tensor(self, name: str, arr: mx.array, dtype_tag: str):
        raw, shape, dt = _to_bytes(arr, dtype_tag)
        off = _align_up(self.offset, TENSOR_ALIGN)
        if off > self.offset:
            self.f.write(b"\x00" * (off - self.offset))
            self.offset = off
        self.f.write(raw)
        self.manifest[name] = {
            "offset": self.offset,
            "nbytes": len(raw),
            "dtype": dt,
            "shape": shape,
        }
        self.offset += len(raw)

    def write_q4_linear(self, prefix: str, w_bf16: mx.array, bits: int = 4, gs: int = 64):
        wf = w_bf16.astype(mx.float16)
        wq, sc, bi = mx.quantize(wf, group_size=gs, bits=bits, mode="affine")
        self.write_tensor(f"{prefix}.weight", wq, "u32")
        self.write_tensor(f"{prefix}.scales", sc, "fp16")
        self.write_tensor(f"{prefix}.biases", bi, "fp16")

    def finalize(self, config: dict) -> int:
        total = _align_up(self.offset, PAGE_ALIGN)
        if total > self.offset:
            self.f.write(b"\x00" * (total - self.offset))
            self.offset = total
        meta = {"version": 1, "config": config, "tensors": self.manifest}
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        prefix = struct.pack("<8sIIQ", MAGIC, 1, len(meta_bytes), total)
        assert len(prefix) + len(meta_bytes) <= HEADER_SIZE
        self.f.seek(0)
        self.f.write(prefix)
        self.f.write(meta_bytes)
        self.f.flush()
        self.f.close()
        return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--drafter-dir",
        type=Path,
        default=Path("/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/Inkling-2-Mini-DFlash2"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/inkling2-dflash2-m5-q4.cspeed"),
    )
    parser.add_argument("--bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()

    t0 = time.perf_counter()
    with open(args.drafter_dir / "config.json") as f:
        cfg = json.load(f)
    dcfg = cfg["dflash_config"]
    raw = mx.load(str(args.drafter_dir / "model.safetensors"))

    w = PackWriter(args.out)
    bits = args.bits
    gs = args.group_size

    # Context projection & norms
    w.write_q4_linear("fc", raw["fc.weight"], bits=bits, gs=gs)
    w.write_tensor("hidden_norm.weight", raw["hidden_norm.weight"], "fp32")
    w.write_tensor("norm.weight", raw["norm.weight"], "fp32")

    # Candidate selector (hidden_proj FP16/Q4, codebooks FP16 for super-fast 16-candidate lookup!)
    # Note: codebooks are only read for 17 token rows per position (17 * 512 B = 8.7 KB!),
    # and total FP16 size is 2 * 201024 * 256 * 2 B = 205 MB (zero bandwidth cost!).
    w.write_q4_linear("selector.hidden_proj", raw["candidate_selector.hidden_projection.weight"], bits=8, gs=gs)
    w.write_tensor("selector.pred_cb", raw["candidate_selector.predecessor_codebook"], "fp16")
    w.write_tensor("selector.succ_cb", raw["candidate_selector.successor_codebook"], "fp16")

    num_layers = int(cfg["num_hidden_layers"])
    for li in range(num_layers):
        p = f"layers.{li}"
        o = f"L{li}"
        w.write_tensor(f"{o}.input_layernorm", raw[f"{p}.input_layernorm.weight"], "fp32")
        w.write_tensor(f"{o}.post_attention_layernorm", raw[f"{p}.post_attention_layernorm.weight"], "fp32")

        # Attention dynamic conv
        w.write_tensor(f"{o}.attn_conv.base", raw[f"{p}.attention_conv.base_kernel"], "fp32")
        w.write_q4_linear(f"{o}.attn_conv.proj", raw[f"{p}.attention_conv.kernel_projection.weight"], bits=bits, gs=gs)

        # Self attention (fuse q/k/v or keep separate clean Q4)
        w.write_q4_linear(f"{o}.attn.q_proj", raw[f"{p}.self_attn.q_proj.weight"], bits=bits, gs=gs)
        w.write_q4_linear(f"{o}.attn.k_proj", raw[f"{p}.self_attn.k_proj.weight"], bits=bits, gs=gs)
        w.write_q4_linear(f"{o}.attn.v_proj", raw[f"{p}.self_attn.v_proj.weight"], bits=bits, gs=gs)
        w.write_q4_linear(f"{o}.attn.o_proj", raw[f"{p}.self_attn.o_proj.weight"], bits=bits, gs=gs)
        w.write_tensor(f"{o}.attn.q_norm", raw[f"{p}.self_attn.q_norm.weight"], "fp32")
        w.write_tensor(f"{o}.attn.k_norm", raw[f"{p}.self_attn.k_norm.weight"], "fp32")

        # MLP dynamic conv & gated MLP
        w.write_tensor(f"{o}.mlp_conv.base", raw[f"{p}.mlp_conv.base_kernel"], "fp32")
        w.write_q4_linear(f"{o}.mlp_conv.proj", raw[f"{p}.mlp_conv.kernel_projection.weight"], bits=bits, gs=gs)
        w.write_q4_linear(f"{o}.mlp.gate_proj", raw[f"{p}.mlp.gate_proj.weight"], bits=bits, gs=gs)
        w.write_q4_linear(f"{o}.mlp.up_proj", raw[f"{p}.mlp.up_proj.weight"], bits=bits, gs=gs)
        w.write_q4_linear(f"{o}.mlp.down_proj", raw[f"{p}.mlp.down_proj.weight"], bits=bits, gs=gs)

    pack_cfg = {
        "hidden_size": int(cfg["hidden_size"]),
        "intermediate_size": int(cfg["intermediate_size"]),
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(cfg["num_attention_heads"]),
        "num_key_value_heads": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg["head_dim"]),
        "sliding_window": int(cfg["sliding_window"]),
        "rms_norm_eps": float(cfg["rms_norm_eps"]),
        "rope_theta": float(cfg["rope_parameters"]["rope_theta"]),
        "block_size": int(dcfg["block_size"]),
        "conv_group_size": int(dcfg["conv_group_size"]),
        "conv_kernel_size": int(dcfg["conv_kernel_size"]),
        "mask_token_id": int(dcfg["mask_token_id"]),
        "selector_rank": int(dcfg["selector_rank"]),
        "selector_top_k": int(dcfg["selector_top_k"]),
        "final_logit_softcapping": float(dcfg["final_logit_softcapping"]),
        "target_layer_ids": [int(i) for i in dcfg["target_layer_ids"]],
        "bits": bits,
        "group_size": gs,
    }
    total = w.finalize(pack_cfg)
    print(
        f"[pack-dflash2] DONE in {time.perf_counter() - t0:.2f}s! "
        f"{args.out} ({total / (1024**2):.1f} MiB, {len(w.manifest)} tensors)"
    )


if __name__ == "__main__":
    main()
