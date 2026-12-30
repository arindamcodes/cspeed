#!/usr/bin/env python3
"""Convert a v1 .cspeed pack into Basalt Block-Interleaved Superblock Layout v2.

Repacks MoE w13 & w2 (3-bit, gs=64) from 3/6 disjoint planar streams into 1 contiguous
cache-line-friendly superblock stream (0 bytes bloat, 100% bit-identical weights):
  - L{li}.mlp.w13.superblock: [128, 1152, 36, 14] uint32 (56B per (gate_grp, up_grp) pair)
      [meta_g (u16 scale | u16 bias<<16), wg0..5, meta_u, wu0..5]
  - L{li}.mlp.w2.superblock : [128, 2304, 18,  7] uint32 (28B per 64-weight group)
      [meta (u16 scale | u16 bias<<16), w0..5]
"""
from __future__ import annotations

import argparse
import json
import mmap
import struct
import time
from pathlib import Path

import numpy as np

MAGIC = b"CSPDM5V1"
HEADER_SIZE = 256 * 1024
TENSOR_ALIGN = 256
PAGE_ALIGN = 16384


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def convert(in_path: Path, out_path: Path) -> None:
    t0 = time.perf_counter()
    with open(in_path, "rb") as fin:
        mm = mmap.mmap(fin.fileno(), 0, access=mmap.ACCESS_READ)
        magic, ver, meta_len, _total_sz = struct.unpack("<8sIIQ", mm[:24])
        assert magic == MAGIC, f"Bad magic: {magic!r}"
        meta = json.loads(mm[24 : 24 + meta_len].decode("utf-8"))
        cfg = dict(meta["config"])
        tensors = meta["tensors"]
        assert cfg.get("expert_bits", 3) == 3 and cfg.get("group_size", 64) == 64

        out_path.parent.mkdir(parents=True, exist_ok=True)
        new_manifest: dict[str, dict] = {}
        skip_names: set[str] = set()
        for li in range(cfg["num_hidden_layers"]):
            for p in (f"L{li}.mlp.w13", f"L{li}.mlp.w2"):
                skip_names.update((f"{p}.weight", f"{p}.scales", f"{p}.biases"))

        with open(out_path, "wb") as fout:
            fout.write(b"\x00" * HEADER_SIZE)
            off = HEADER_SIZE

            def write_bytes(name: str, raw: bytes | memoryview, shape: list[int], dtype: str):
                nonlocal off
                aoff = align_up(off, TENSOR_ALIGN)
                if aoff > off:
                    fout.write(b"\x00" * (aoff - off))
                    off = aoff
                fout.write(raw)
                nbytes = raw.nbytes if hasattr(raw, "nbytes") else len(raw)
                new_manifest[name] = {
                    "offset": off,
                    "nbytes": nbytes,
                    "dtype": dtype,
                    "shape": shape,
                }
                off += nbytes

            # 1. Copy all non-MoE tensors verbatim
            for name, info in tensors.items():
                if name in skip_names:
                    continue
                s, n = info["offset"], info["nbytes"]
                write_bytes(name, memoryview(mm)[s : s + n], info["shape"], info["dtype"])

            # 2. Interleave MoE w13 & w2 into Basalt Superblock Layout v2!
            for li in range(cfg["num_hidden_layers"]):
                # W13: [128, 2304, 216] u32 + [128, 2304, 36] fp16 scales/biases -> [128, 1152, 36, 14] u32
                t_w = tensors[f"L{li}.mlp.w13.weight"]
                t_s = tensors[f"L{li}.mlp.w13.scales"]
                t_b = tensors[f"L{li}.mlp.w13.biases"]
                w = np.frombuffer(mm, dtype=np.uint32, count=t_w["nbytes"] // 4, offset=t_w["offset"]).reshape(128, 1152, 2, 36, 6)
                s = np.frombuffer(mm, dtype=np.uint16, count=t_s["nbytes"] // 2, offset=t_s["offset"]).reshape(128, 1152, 2, 36)
                b = np.frombuffer(mm, dtype=np.uint16, count=t_b["nbytes"] // 2, offset=t_b["offset"]).reshape(128, 1152, 2, 36)
                meta_u32 = (s.astype(np.uint32) | (b.astype(np.uint32) << 16))[..., None]
                sb13 = np.concatenate([meta_u32, w], axis=-1)  # [128, 1152, 2, 36, 7]
                sb13 = np.ascontiguousarray(sb13.transpose(0, 1, 3, 2, 4).reshape(128, 1152, 36, 14))
                write_bytes(f"L{li}.mlp.w13.superblock", memoryview(sb13.ravel().view(np.uint8)), [128, 1152, 36, 14], "u32")
                del sb13, meta_u32, w, s, b

                # W2: [128, 2304, 108] u32 + [128, 2304, 18] fp16 scales/biases -> [128, 2304, 18, 7] u32
                t_w2 = tensors[f"L{li}.mlp.w2.weight"]
                t_s2 = tensors[f"L{li}.mlp.w2.scales"]
                t_b2 = tensors[f"L{li}.mlp.w2.biases"]
                w2 = np.frombuffer(mm, dtype=np.uint32, count=t_w2["nbytes"] // 4, offset=t_w2["offset"]).reshape(128, 2304, 18, 6)
                s2 = np.frombuffer(mm, dtype=np.uint16, count=t_s2["nbytes"] // 2, offset=t_s2["offset"]).reshape(128, 2304, 18)
                b2 = np.frombuffer(mm, dtype=np.uint16, count=t_b2["nbytes"] // 2, offset=t_b2["offset"]).reshape(128, 2304, 18)
                meta2 = (s2.astype(np.uint32) | (b2.astype(np.uint32) << 16))[..., None]
                sb2 = np.ascontiguousarray(np.concatenate([meta2, w2], axis=-1))  # [128, 2304, 18, 7]
                write_bytes(f"L{li}.mlp.w2.superblock", memoryview(sb2.ravel().view(np.uint8)), [128, 2304, 18, 7], "u32")
                del sb2, meta2, w2, s2, b2

                if (li + 1) % 6 == 0 or li == 23:
                    print(f"[v2-pack] Converted layer {li + 1}/24 ({off / (1024**3):.2f} GiB)")

            total = align_up(off, PAGE_ALIGN)
            if total > off:
                fout.write(b"\x00" * (total - off))

            cfg["layout_version"] = 2
            header_json = json.dumps({"version": 1, "config": cfg, "tensors": new_manifest}, separators=(",", ":")).encode("utf-8")
            prefix = struct.pack("<8sIIQ", MAGIC, 1, len(header_json), total)
            assert len(prefix) + len(header_json) <= HEADER_SIZE
            fout.seek(0)
            fout.write(prefix)
            fout.write(header_json)

        mm.close()
    dt = time.perf_counter() - t0
    print(f"[v2-pack] DONE in {dt:.2f}s -> {out_path} ({out_path.stat().st_size / (1024**3):.3f} GiB, {len(new_manifest)} tensors)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/inkling2-mini-m5-q4e3.cspeed")
    ap.add_argument("--out", dest="out_path", default="/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/inkling2-mini-m5-q4e3-v2.cspeed")
    args = ap.parse_args()
    convert(Path(args.in_path), Path(args.out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
