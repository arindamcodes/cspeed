#!/usr/bin/env python3
"""Convert a local Gemma 4 dense GGUF (e.g. Ollama QAT Q4_0 + Q6_K embedding) into a standard
HuggingFace-layout BF16/F32 safetensors directory consumable by `tools/convert/convert.py`.

100% CPU-only: preserves every QAT weight directly from the GGUF (F32 norms & layer scalars kept
in F32 without rounding; Q4_0 projections & Q6_K tied embedding dequantized in float32 and stored
as IEEE RNE BF16 for exact FP8/NVFP4 packing by `checkpoint_gemma4.py`).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import struct
import sys
import time

import numpy as np

# Reuse proven GG-3 / GG-3b norm and projection mapping
GG2HF_NORM = {
    "attn_q_norm": "self_attn.q_norm.weight",
    "attn_k_norm": "self_attn.k_norm.weight",
    "attn_norm": "input_layernorm.weight",
    "post_attention_norm": "post_attention_layernorm.weight",
    "ffn_norm": "pre_feedforward_layernorm.weight",
    "post_ffw_norm": "post_feedforward_layernorm.weight",
}

GG2HF_PROJ = {
    "attn_q": "self_attn.q_proj.weight",
    "attn_k": "self_attn.k_proj.weight",
    "attn_v": "self_attn.v_proj.weight",
    "attn_output": "self_attn.o_proj.weight",
    "ffn_gate": "mlp.gate_proj.weight",
    "ffn_up": "mlp.up_proj.weight",
    "ffn_down": "mlp.down_proj.weight",
}

REF_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "README.md",
)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even float32 -> raw BF16 uint16."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding_bias) >> np.uint32(16)).astype("<u2")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to local Gemma 4 QAT GGUF file")
    ap.add_argument("--ref", required=True, help="Path to HF config/tokenizer directory")
    ap.add_argument("--out", required=True, help="Output directory for HF BF16/F32 safetensors checkpoint")
    ap.add_argument("--ggufmini-dir", default="/root/cogitx_speed_v01/cogitx_g4",
                    help="Directory containing ggufmini.py")
    ap.add_argument("--embed-chunk-rows", type=int, default=4096)
    args = ap.parse_args()

    t0 = time.time()
    sys.path.insert(0, args.ggufmini_dir)
    from ggufmini import GGUF  # type: ignore

    gguf_path = pathlib.Path(args.gguf).resolve()
    ref_dir = pathlib.Path(args.ref).resolve()
    out_dir = pathlib.Path(args.out).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # Copy config & tokenizer assets verbatim
    for fn in REF_FILES:
        src = ref_dir / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    print(f"[gguf->ckpt] reading {gguf_path} (n_layers={n_layers})", flush=True)
    G = GGUF(gguf_path)

    # Build ordered tensor plan: (hf_name, gguf_name, out_dtype, shape, nbytes)
    P = "model.language_model."
    plan: list[tuple[str, str, str, tuple[int, ...], int]] = []

    def add(hf_name: str, gg_name: str, out_dtype: str) -> None:
        t = G.tensors[gg_name]
        shape = tuple(int(d) for d in t.shape)
        elem = 4 if out_dtype == "F32" else 2
        nbytes = int(np.prod(shape, dtype=np.int64)) * elem
        plan.append((hf_name, gg_name, out_dtype, shape, nbytes))

    add(P + "embed_tokens.weight", "token_embd.weight", "BF16")
    add(P + "norm.weight", "output_norm.weight", "F32")

    for l in range(n_layers):
        L = f"{P}layers.{l}."
        b = f"blk.{l}."
        for gg_k, hf_k in GG2HF_PROJ.items():
            gname = b + gg_k + ".weight"
            if gname in G.tensors:
                add(L + hf_k, gname, "BF16")
        for gg_k, hf_k in GG2HF_NORM.items():
            add(L + hf_k, b + gg_k + ".weight", "F32")
        add(L + "layer_scalar", b + "layer_output_scale.weight", "F32")

    # Build safetensors header (64-byte aligned offsets)
    header: dict[str, dict] = {}
    cursor = 0
    for hf_name, _, out_dtype, shape, nbytes in plan:
        header[hf_name] = {
            "dtype": out_dtype,
            "shape": list(shape),
            "data_offsets": [cursor, cursor + nbytes],
        }
        cursor += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad

    st_path = out_dir / "model.safetensors"
    print(f"[gguf->ckpt] writing {len(plan)} tensors ({cursor / (1 << 30):.2f} GiB) -> {st_path}", flush=True)
    with st_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for idx, (hf_name, gg_name, out_dtype, shape, nbytes) in enumerate(plan):
            if gg_name == "token_embd.weight":
                rows = shape[0]
                written = 0
                for r0 in range(0, rows, args.embed_chunk_rows):
                    r1 = min(rows, r0 + args.embed_chunk_rows)
                    x = G.dequant(gg_name, slice(r0, r1))
                    if not np.isfinite(x).all():
                        raise ValueError(f"{gg_name}[{r0}:{r1}] has non-finite values")
                    buf = f32_to_bf16_u16(x)
                    f.write(memoryview(buf).cast("B"))
                    written += buf.nbytes
                assert written == nbytes, (written, nbytes)
            else:
                x = G.dequant(gg_name)
                if not np.isfinite(x).all():
                    raise ValueError(f"{gg_name} has non-finite values")
                if out_dtype == "F32":
                    buf = np.ascontiguousarray(x, dtype="<f4")
                else:
                    buf = f32_to_bf16_u16(x)
                assert buf.nbytes == nbytes, (hf_name, buf.nbytes, nbytes)
                f.write(memoryview(buf).cast("B"))
            if (idx + 1) % 100 == 0 or idx + 1 == len(plan):
                print(f"  [{idx + 1}/{len(plan)}] {time.time() - t0:.1f}s", flush=True)

    print(f"[gguf->ckpt] done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
