#!/usr/bin/env python3
"""Teacher-forced PPL, NLL delta, Top-1 agreement, and batch-identity check across FP16, INT8, FP8, NVFP4."""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile

MODEL = os.environ.get("MODEL_PATH", "./models/Inkling-2-Mini-NVFP4-MX8.basalt")
STOCK_BIN = os.environ.get("STOCK_BASALT_BIN", "./bin/basalt")
PAGED_BIN = os.environ.get("BASALT_BIN", "./bin/basalt")
PREFILL_IDS = pathlib.Path("./data/bench/inkling2/prefill.ids")
CONV_IDS = pathlib.Path("/home/arind/basalt-paged-kv-lab/basalt/data/bench/inkling2/conv.ids")


def load_ids(path: pathlib.Path, limit: int) -> list[int]:
    txt = path.read_text().strip()
    ids = [int(x) for x in txt.replace("\n", ",").split(",") if x.strip()]
    return ids[:limit]


def run_score(binary: str, extra_args: list[str], ids: list[int], start_pos: int, label: str) -> dict[int, tuple[int, float, int]]:
    """Run teacher-forced score=start_pos and return {pos: (target_tok, nll, top1_tok)}."""
    with tempfile.TemporaryDirectory() as td:
        ppl_out = pathlib.Path(td) / "ppl.tsv"
        err_log = pathlib.Path(td) / "err.log"
        cmd = [
            binary, "--serve",
            "--model", MODEL,
            "--max-context", "8192",
            "--vram-reserve-mib", "2048",
            "--ram-reserve-mib", "2048",
            "--ppl-out", str(ppl_out),
            *extra_args,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(err_log, "w"), text=True, bufsize=1)
        try:
            ready = False
            for line in proc.stdout:
                if line.startswith("READY"):
                    ready = True
                    break
            if not ready:
                raise RuntimeError(f"{label} failed to become READY:\n{err_log.read_text()[-1000:]}")
            id_str = ",".join(str(x) for x in ids)
            # GEN <n_new> score=<start_pos> score_top=1 <ids>
            proc.stdin.write(f"GEN 1 score={start_pos} score_top=1 {id_str}\n")
            proc.stdin.flush()
            for line in proc.stdout:
                if line.startswith("DONE") or line.startswith("ERR"):
                    if line.startswith("ERR"):
                        raise RuntimeError(f"{label} score ERR: {line.strip()}")
                    break
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()

        rows: dict[int, tuple[int, float, int]] = {}
        for line in ppl_out.read_text().splitlines():
            parts = line.strip().split("\t")
            if len(parts) < 5 or parts[0] == "pos":
                continue
            pos = int(parts[0])
            target = int(parts[1])
            nll = float(parts[2])
            top1_tok = int(parts[4].split(":")[0])
            rows[pos] = (target, nll, top1_tok)
        return rows


def run_diag_batch_check(kv_fmt: str) -> tuple[bool, str]:
    cmd = [
        PAGED_BIN,
        "--model", MODEL,
        "--max-context", "8192",
        "--vram-reserve-mib", "2048",
        "--ram-reserve-mib", "2048",
        "--kv", kv_fmt,
        "--paged-kv",
        "--max-running", "4",
        "--tokens-file", str(CONV_IDS),
        "--diag-batch-check",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    tail = (r.stdout + "\n" + r.stderr).strip().splitlines()[-8:]
    return r.returncode == 0, "\n".join(tail)


def main():
    ids = load_ids(PREFILL_IDS, 1280)
    start_pos = 256  # score 1,023 positions (256..1278) over deep context!
    print(f"=== Teacher-Forced PPL & Top-1 Agreement (1,023 tokens: pos {start_pos}..{len(ids)-2}) ===", flush=True)

    arms = [
        ("stock_fp16",  STOCK_BIN, ["--kv", "fp16"]),
        ("paged_fp16",  PAGED_BIN, ["--kv", "fp16",  "--paged-kv"]),
        ("paged_int8",  PAGED_BIN, ["--kv", "int8",  "--paged-kv"]),
        ("paged_fp8",   PAGED_BIN, ["--kv", "fp8",   "--paged-kv"]),
        ("paged_nvfp4", PAGED_BIN, ["--kv", "nvfp4", "--paged-kv"]),
    ]

    ref_rows = None
    results = []
    for label, binary, flags in arms:
        rows = run_score(binary, flags, ids, start_pos, label)
        n = len(rows)
        mean_nll = sum(v[1] for v in rows.values()) / max(1, n)
        ppl = math.exp(mean_nll)
        if ref_rows is None:
            ref_rows = rows
            mean_abs_dnll = 0.0
            max_abs_dnll = 0.0
            top1_agree = 100.0
        else:
            diffs = [abs(rows[p][1] - ref_rows[p][1]) for p in ref_rows if p in rows]
            agree = sum(1 for p in ref_rows if p in rows and rows[p][2] == ref_rows[p][2])
            mean_abs_dnll = sum(diffs) / max(1, len(diffs))
            max_abs_dnll = max(diffs) if diffs else 0.0
            top1_agree = 100.0 * agree / max(1, len(diffs))
        rec = {
            "label": label,
            "scored_tokens": n,
            "ppl": round(ppl, 4),
            "mean_nll": round(mean_nll, 5),
            "mean_abs_dnll_vs_fp16": round(mean_abs_dnll, 6),
            "max_abs_dnll_vs_fp16": round(max_abs_dnll, 6),
            "top1_agree_vs_fp16_pct": round(top1_agree, 2),
        }
        results.append(rec)
        print(
            f"  [{label:11s}] n={n} PPL={rec['ppl']:.4f} | "
            f"mean|dNLL|={rec['mean_abs_dnll_vs_fp16']:.6f} max|dNLL|={rec['max_abs_dnll_vs_fp16']:.6f} | "
            f"Top-1 vs FP16={rec['top1_agree_vs_fp16_pct']:.2f}%",
            flush=True,
        )

    print("\n=== --diag-batch-check Bitwise Batch Invariance (--paged-kv, 4 slots) ===", flush=True)
    batch_checks = {}
    for fmt in ("int8", "fp8", "nvfp4"):
        ok, tail = run_diag_batch_check(fmt)
        batch_checks[fmt] = {"ok": ok, "tail": tail}
        print(f"  [--paged-kv --kv {fmt:5s}] PASS={ok}", flush=True)
        for ln in tail.splitlines()[-3:]:
            print(f"    {ln}", flush=True)

    out_path = pathlib.Path("/home/arind/basalt-paged-kv-lab/bench/ppl_and_parity.json")
    out_path.write_text(json.dumps({"ppl": results, "batch_checks": batch_checks}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
