#!/usr/bin/env python3
"""Mixed-family shared-prefix + slot-turnover churn benchmark for cspeed (Audit Pages 3, 4 & 10).

Tests two workloads that expose multi-family Cascade attention and slot-agnostic CUDA Graph replay:
  1. three_families_plus_1: 16 concurrent clients (7 Family A @ ~8.5K + 4 Family B @ ~6.5K +
     4 Family C @ ~10.5K + 1 Independent @ ~1K). Without multi-family Cascade, the 1 independent
     client collapses global prefix intersection to 0.
  2. slot_turnover_churn: 40 staggered requests across 16 concurrent worker threads with varied
     max_tokens (64..192) so slots continuously finish and rotate, measuring CUDA Graph replay
     stability and p95/p99 latency under churn.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.request


def make_family_prompt(name: str, repeats: int) -> str:
    header = (
        f"You are cogitx-slm-moe operating in tenant domain '{name}'. "
        f"Follow strict engineering specifications, cite policy IDs, and answer concisely.\n\n"
    )
    lines = [
        f"[{name} Rule {i:03d}] Cluster {name}-{i % 12:02d} enforces SLO p99 <= {90 + (i % 7) * 15}ms, "
        f"paged block size 32, radix prefix isolation, zero-copy CoW forking, and deterministic replay "
        f"for tool call schema {name}_rpc_{i % 19:02d} with audit tag {name.upper()}-{1000 + i}."
        for i in range(1, repeats + 1)
    ]
    return header + "\n".join(lines)


QUESTIONS = [
    "Summarize the key latency SLO constraints in 3 concise bullet points.",
    "Explain why isolated Radix Trie prefix families prevent cross-tenant interference.",
    "Describe how Copy-on-Write block forking behaves when two sessions diverge mid-block.",
    "List 3 metrics to track when diagnosing CUDA Graph replay misses under slot churn.",
    "How does FlashAttention-2 Cascade reduce memory bandwidth on shared prompts?",
    "Compare FP8 and NVFP4 KV cache capacity trade-offs for 64 resident users.",
    "What happens during leaf-first LRU vs LFU eviction when active blocks are pinned?",
    "Give 3 guidelines for keeping inter-token latency flat under mixed prefill and decode.",
]


def send_stream_req(base_url: str, model: str, sys_prompt: str, user_q: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_q},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.perf_counter()
    ttft_s = None
    prompt_toks = 0
    cached_toks = 0
    comp_toks = 0
    ok = True
    err = ""
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                ev = json.loads(body)
                choices = ev.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                if ev.get("usage"):
                    u = ev["usage"]
                    prompt_toks = u.get("prompt_tokens", prompt_toks)
                    comp_toks = u.get("completion_tokens", comp_toks)
                    cached_toks = (u.get("prompt_tokens_details") or {}).get("cached_tokens", cached_toks)
    except Exception as e:
        ok = False
        err = str(e)
    total_s = time.perf_counter() - t0
    if ttft_s is None:
        ttft_s = total_s
    decode_s = max(0.05, total_s - ttft_s)
    return {
        "ok": ok,
        "err": err,
        "total_s": total_s,
        "ttft_ms": ttft_s * 1000.0,
        "user_tps": comp_toks / decode_s if comp_toks > 0 else 0.0,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
    }


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_mixed_families(base_url: str, model: str, max_tokens: int) -> dict:
    fam_a = make_family_prompt("cartesian_grocery", 110)   # ~8.5K tokens
    fam_b = make_family_prompt("workplace_ops", 85)        # ~6.5K tokens
    fam_c = make_family_prompt("mmm_mapping", 135)         # ~10.5K tokens
    indep = make_family_prompt("solo_independent", 14)     # ~1.0K unique tokens

    # Warm the 3 shared families sequentially so all 3 live in the Radix Trie
    print("  [mixed] warming 3 shared prompt families...", flush=True)
    for tag, sp in [("A", fam_a), ("B", fam_b), ("C", fam_c)]:
        w = send_stream_req(base_url, model, sp, "Reply OK.", 8)
        print(f"    warm {tag}: ok={w['ok']} prompt={w['prompt_tokens']} ttft={w['ttft_ms']:.0f}ms", flush=True)

    # Launch 16 concurrent clients: 7 Family A + 4 Family B + 4 Family C + 1 Independent
    jobs = (
        [(fam_a, f"[A-{i}] " + QUESTIONS[i % len(QUESTIONS)], max_tokens) for i in range(7)]
        + [(fam_b, f"[B-{i}] " + QUESTIONS[(i + 2) % len(QUESTIONS)], max_tokens) for i in range(4)]
        + [(fam_c, f"[C-{i}] " + QUESTIONS[(i + 4) % len(QUESTIONS)], max_tokens) for i in range(4)]
        + [(indep, "[INDEP-0] Write a short overview of lock-free ring buffers in C++20.", max_tokens)]
    )

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = [ex.submit(send_stream_req, base_url, model, sp, q, mt) for sp, q, mt in jobs]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    ok_res = [r for r in res if r["ok"]]
    tot_comp = sum(r["completion_tokens"] for r in ok_res)
    tot_prompt = sum(r["prompt_tokens"] for r in ok_res)
    tot_cached = sum(r["cached_tokens"] for r in ok_res)
    ttfts = [r["ttft_ms"] for r in ok_res]
    user_tps = [r["user_tps"] for r in ok_res]
    summary = {
        "workload": "three_families_plus_1",
        "concurrency": len(jobs),
        "ok": len(ok_res),
        "wall_s": wall_s,
        "agg_decode_tps": tot_comp / wall_s if wall_s > 0 else 0.0,
        "mean_user_tps": statistics.mean(user_tps) if user_tps else 0.0,
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": pct(ttfts, 95),
        "cache_hit_pct": (100.0 * tot_cached / tot_prompt) if tot_prompt else 0.0,
        "total_completion_tokens": tot_comp,
    }
    print(
        f"  [Mixed 7+4+4+1] ok={summary['ok']}/16 wall={wall_s:.2f}s | "
        f"agg={summary['agg_decode_tps']:.1f} tok/s (user={summary['mean_user_tps']:.1f}) | "
        f"TTFT p50={summary['ttft_p50_ms']:.0f}ms p95={summary['ttft_p95_ms']:.0f}ms | "
        f"cached={summary['cache_hit_pct']:.1f}%",
        flush=True,
    )
    return summary


def run_slot_churn(base_url: str, model: str, workers: int = 16, total_reqs: int = 40) -> dict:
    # Mix of 2 shared families + staggered output lengths (64..192) to force continuous slot turnover!
    fam_a = make_family_prompt("cartesian_grocery", 110)
    fam_b = make_family_prompt("workplace_ops", 85)
    jobs = []
    for i in range(total_reqs):
        sp = fam_a if (i % 3 != 0) else fam_b
        mt = 64 + (i % 5) * 32  # 64, 96, 128, 160, 192 -> continuous slot turnover every few steps!
        q = f"[Churn-{i:02d}] " + QUESTIONS[i % len(QUESTIONS)]
        jobs.append((sp, q, mt))

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(send_stream_req, base_url, model, sp, q, mt) for sp, q, mt in jobs]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    ok_res = [r for r in res if r["ok"]]
    tot_comp = sum(r["completion_tokens"] for r in ok_res)
    tot_prompt = sum(r["prompt_tokens"] for r in ok_res)
    tot_cached = sum(r["cached_tokens"] for r in ok_res)
    ttfts = [r["ttft_ms"] for r in ok_res]
    user_tps = [r["user_tps"] for r in ok_res]
    summary = {
        "workload": "slot_turnover_churn",
        "workers": workers,
        "total_reqs": total_reqs,
        "ok": len(ok_res),
        "wall_s": wall_s,
        "agg_decode_tps": tot_comp / wall_s if wall_s > 0 else 0.0,
        "mean_user_tps": statistics.mean(user_tps) if user_tps else 0.0,
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": pct(ttfts, 95),
        "cache_hit_pct": (100.0 * tot_cached / tot_prompt) if tot_prompt else 0.0,
        "total_completion_tokens": tot_comp,
    }
    print(
        f"  [Churn {total_reqs} reqs @ {workers} slots] ok={summary['ok']}/{total_reqs} wall={wall_s:.2f}s | "
        f"agg={summary['agg_decode_tps']:.1f} tok/s (user={summary['mean_user_tps']:.1f}) | "
        f"TTFT p50={summary['ttft_p50_ms']:.0f}ms p95={summary['ttft_p95_ms']:.0f}ms | "
        f"cached={summary['cache_hit_pct']:.1f}%",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=f"http://127.0.0.1:{os.environ.get('PORT', '8000')}/v1")
    ap.add_argument("--model", default="cogitx-slm-moe")
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    m = run_mixed_families(args.url, args.model, args.max_tokens)
    c = run_slot_churn(args.url, args.model, workers=16, total_reqs=40)
    out = {"url": args.url, "model": args.model, "mixed_families": m, "slot_churn": c}
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
