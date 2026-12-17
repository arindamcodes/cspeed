#!/usr/bin/env python3
"""20-task deterministic accuracy benchmark (NIAH, Math, Code/Systems, JSON/Tool Calling) + concurrent speed & DSpark stats."""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request


# Build a ~6,000-token haystack with 5 hidden needles at 10%, 30%, 50%, 70%, 90% depth.
NEEDLES = [
    (12,  "ALPHA-7419", "project_codename_west",   "ORION-WEST-7419"),
    (36,  "BRAVO-3852", "backup_vault_pin",        "PIN-3852-DELTA"),
    (60,  "CHARLIE-9064", "telemetry_shard_port",  "PORT-9064"),
    (84,  "DELTA-5128", "failover_region_code",    "AP-SOUTH-5128"),
    (108, "ECHO-6631",  "audit_signing_epoch",     "EPOCH-6631-OMEGA"),
]


def build_haystack() -> str:
    lines = [
        "You are cogitx-slm-moe, a precise technical assistant. Answer concisely and follow formatting rules strictly.\n",
        "=== LONG-CONTEXT OPERATIONS ARCHIVE ===\n",
    ]
    needle_map = {idx: (tag, key, val) for idx, tag, key, val in NEEDLES}
    for i in range(1, 125):
        if i in needle_map:
            tag, key, val = needle_map[i]
            lines.append(
                f"[RECORD {i:03d} | TAG={tag}] IMPORTANT OVERRIDE ENTRY: The exact value of `{key}` is `{val}`. "
                f"Preserve `{val}` verbatim whenever asked for `{key}`."
            )
        lines.append(
            f"[ENTRY {i:03d}] Cluster node-{i % 16:02d} completed routine checkpoint rotation at tick {10000 + i * 17}. "
            f"Disk queue depth remained nominal, thermal headroom stayed within envelope, and replication lag measured "
            f"{(i % 7) + 1}.{i % 10} ms across zone-{(i % 3) + 1} with zero packet drops or checksum retries."
        )
    return "\n".join(lines)


HAYSTACK = build_haystack()


TASKS = [
    # 5 Needle-in-a-Haystack tasks (deep full-attention KV retrieval across ~6K tokens)
    ("niah", "n1", "From the operations archive above, what is the exact value of `project_codename_west`? Reply with ONLY the value.", lambda t: "ORION-WEST-7419" in t),
    ("niah", "n2", "From the operations archive above, what is the exact value of `backup_vault_pin`? Reply with ONLY the value.", lambda t: "PIN-3852-DELTA" in t),
    ("niah", "n3", "From the operations archive above, what is the exact value of `telemetry_shard_port`? Reply with ONLY the value.", lambda t: "PORT-9064" in t),
    ("niah", "n4", "From the operations archive above, what is the exact value of `failover_region_code`? Reply with ONLY the value.", lambda t: "AP-SOUTH-5128" in t),
    ("niah", "n5", "From the operations archive above, what is the exact value of `audit_signing_epoch`? Reply with ONLY the value.", lambda t: "EPOCH-6631-OMEGA" in t),

    # 5 Deterministic Math & Logic tasks
    ("math", "m1", "Compute 347 * 28 + 195. Reply with ONLY the integer.", lambda t: "9911" in t.replace(",", "")),
    ("math", "m2", "A GPU has 8 full-attention visits at 10 KiB/token. How many MiB do 16,384 tokens take? (1 MiB = 1024 KiB). Reply with ONLY the integer.", lambda t: "160" in t),
    ("math", "m3", "If 16 users share an 8,192-token prefix and each adds 256 unique tokens, how many total physical tokens are stored with zero-copy prefix sharing? Reply with ONLY the integer.", lambda t: "12288" in t.replace(",", "")),
    ("math", "m4", "Solve for x: 7x - 19 = 5x + 23. Reply with ONLY the integer.", lambda t: re.search(r"\b21\b", t) is not None),
    ("math", "m5", "What is 2^15 minus 1024? Reply with ONLY the integer.", lambda t: "31744" in t.replace(",", "")),

    # 5 Coding & Systems QA tasks
    ("code", "c1", "In Python, what is the output of: `print(sum(i*i for i in range(1, 6)))`? Reply with ONLY the integer.", lambda t: re.search(r"\b55\b", t) is not None),
    ("code", "c2", "In C++, with `kBlockSize = 32` (`kBlockShift = 5`), what is `(100 >> 5)` and `(100 & 31)`? Reply as `Q,R`.", lambda t: "3,4" in t.replace(" ", "")),
    ("code", "c3", "What HTTP status code means 'Service Unavailable'? Reply with ONLY the 3-digit integer.", lambda t: "503" in t),
    ("code", "c4", "In binary, what is the decimal value of `0b101101`? Reply with ONLY the integer.", lambda t: re.search(r"\b45\b", t) is not None),
    ("code", "c5", "What is the time complexity of looking up a key in an average-case hash table? Reply in Big-O notation like O(1).", lambda t: "O(1)" in t.replace(" ", "")),

    # 5 Strict JSON / Structured Output tasks
    ("json", "j1", 'Return ONLY valid JSON with exact keys {"status":"ok","blocks":32,"eviction":"lru"}.', lambda t: _check_json(t, {"status": "ok", "blocks": 32, "eviction": "lru"})),
    ("json", "j2", 'Extract `backup_vault_pin` and `telemetry_shard_port` from the archive and return ONLY valid JSON: {"pin": "...", "port": "..."}.', lambda t: _check_json(t, {"pin": "PIN-3852-DELTA", "port": "PORT-9064"})),
    ("json", "j3", 'Return ONLY valid JSON representing a sorted list of prime numbers between 10 and 20 under key "primes": {"primes": [...]}.', lambda t: _check_json(t, {"primes": [11, 13, 17, 19]})),
    ("json", "j4", 'Return ONLY valid JSON with keys {"kv_format":"nvfp4","bits":4,"lossless_draft":true}.', lambda t: _check_json(t, {"kv_format": "nvfp4", "bits": 4, "lossless_draft": True})),
    ("json", "j5", 'Return ONLY valid JSON computing {"sum": 125+375, "product": 12*15}.', lambda t: _check_json(t, {"sum": 500, "product": 180})),
]


def _check_json(text: str, expected: dict) -> bool:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
        return all(obj.get(k) == v for k, v in expected.items())
    except Exception:
        return False


def wait_ready(port: int, timeout_s: float = 120.0) -> dict:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                b = json.loads(r.read().decode("utf-8"))
                if b.get("loaded"):
                    return b
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Server on port {port} not ready after {timeout_s}s")


def chat_once(port: int, prompt: str) -> tuple[str, int, int]:
    payload = {
        "model": "cogitx-slm-moe",
        "messages": [
            {"role": "system", "content": HAYSTACK},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 512,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        obj = json.loads(r.read().decode("utf-8"))
    msg = obj["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    usage = obj.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    return content, pt, ct


def parse_drafter_stats(log_path: str) -> dict:
    accs, dls = [], []
    warnings = 0
    with open(log_path) as f:
        for ln in f:
            if "restoring drafter snapshot failed" in ln or "radix prefix restore" in ln and "failed" in ln:
                warnings += 1
            m = re.search(r"acc=(\d+)%\s+dl=([0-9.]+)", ln)
            if m:
                accs.append(int(m.group(1)))
                dls.append(float(m.group(2)))
    return {
        "mean_acc_pct": round(sum(accs) / len(accs), 1) if accs else 0.0,
        "mean_dl": round(sum(dls) / len(dls), 2) if dls else 1.0,
        "drafter_samples": len(accs),
        "restore_warnings": warnings,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--run-concurrent", action="store_true")
    ap.add_argument("--levels", default="1,4,8,16")
    args = ap.parse_args()

    bench_dir = os.path.dirname(os.path.abspath(__file__))
    log_path = f"{bench_dir}/eval_{args.label}.log"
    out_path = f"{bench_dir}/eval_{args.label}.json"

    cmd = [args.bin, "serve", "--config", args.config, "--python", os.environ.get("PYTHON_BIN", ".venv/bin/python")]
    print(f"\n=== [{args.label}] starting server ===", flush=True)
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.time()
        wait_ready(args.port)
        print(f"  loaded in {time.time() - t0:.1f}s", flush=True)

        # 1. Run 20-task objective accuracy suite
        by_cat = {"niah": [0, 0], "math": [0, 0], "code": [0, 0], "json": [0, 0]}
        answers = {}
        passed_total = 0
        for cat, tid, prompt, checker in TASKS:
            ans, pt, ct = chat_once(args.port, prompt)
            ok = bool(checker(ans))
            by_cat[cat][1] += 1
            if ok:
                by_cat[cat][0] += 1
                passed_total += 1
            answers[tid] = {"ok": ok, "answer": ans, "prompt_tokens": pt, "cached_tokens": ct}
        print(
            f"  [ACCURACY {args.label}] TOTAL={passed_total}/{len(TASKS)} "
            f"(NIAH={by_cat['niah'][0]}/5, Math={by_cat['math'][0]}/5, "
            f"Code={by_cat['code'][0]}/5, JSON={by_cat['json'][0]}/5)",
            flush=True,
        )

        # 2. Optional concurrent benchmark on the same loaded server
        conc_report = None
        if args.run_concurrent:
            c_json = f"{bench_dir}/conc_{args.label}.json"
            rc = subprocess.call([
                sys.executable, f"{bench_dir}/bench_concurrent.py",
                "--url", f"http://127.0.0.1:{args.port}/v1",
                "--label", args.label,
                "--levels", args.levels,
                "--max-tokens", "192",
                "--temperature", "0.0",
                "--out-json", c_json,
            ])
            if rc != 0:
                raise RuntimeError(f"bench_concurrent failed rc={rc}")
            with open(c_json) as f:
                conc_report = json.load(f)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception:
                pass
        lf.close()
        time.sleep(2.0)

    dstats = parse_drafter_stats(log_path)
    print(f"  [DRAFTER {args.label}] mean_acc={dstats['mean_acc_pct']}% mean_dl={dstats['mean_dl']} restore_warnings={dstats['restore_warnings']}", flush=True)
    with open(out_path, "w") as f:
        json.dump({
            "label": args.label,
            "accuracy_total": passed_total,
            "accuracy_max": len(TASKS),
            "by_category": by_cat,
            "drafter": dstats,
            "answers": answers,
            "concurrent": conc_report,
        }, f, indent=2)


if __name__ == "__main__":
    main()
