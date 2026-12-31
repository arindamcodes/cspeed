#!/usr/bin/env python3
"""18-Experience C=64 High-Concurrency Benchmark for CogitX-Speed 12B QAT + 24-Group Cascade + Option C + Option A."""
from __future__ import annotations

import concurrent.futures
import json
import statistics
import time
import urllib.request

BASE = "http://127.0.0.1:8001"
MODEL = "cogitx-gemma4-12b"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "apparel_search",
            "description": "Search apparel catalog",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "categories": {"type": "array", "items": {"type": "string"}},
                    "max_price": {"type": "number"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recipe_search",
            "description": "Search recipes by ingredients",
            "parameters": {
                "type": "object",
                "properties": {
                    "ingredients": {"type": "array", "items": {"type": "string"}},
                    "diet": {"type": "string"},
                },
                "required": ["ingredients"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pick_results",
            "description": "Pick best result IDs",
            "parameters": {
                "type": "object",
                "properties": {
                    "ids": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["ids"],
            },
        },
    },
]


def make_experience_prompt(exp_id: int) -> str:
    domain = f"EXPERIENCE-{exp_id:02d}"
    lines = [
        f"[{domain}] Dedicated vertical assistant handbook (Experience #{exp_id} of 18). "
        f"Tier-1 returns are accepted within 30 days with original tags. Warehouse WH-{exp_id:02d} handles regional fulfillment. "
        f"VIP members receive 25% seasonal discounts and free 2-day express shipping."
    ]
    for i in range(180):
        lines.append(
            f"Rule {domain}-{i:03d}: Operational guideline for {domain} covering catalog ranking, "
            f"pricing tiers, warranty eligibility, inventory thresholds, and tool schema compliance."
        )
    return "\n".join(lines)


def req_chat(messages: list[dict], max_tokens: int = 128, tools=None, extra: dict | None = None) -> dict:
    payload: dict = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            d = json.loads(r.read().decode("utf-8"))
        dt = time.perf_counter() - t0
    except Exception as e:
        return {"ok": False, "err": str(e)[:160], "dt": time.perf_counter() - t0}
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    tcs = msg.get("tool_calls") or []
    u = d.get("usage") or {}
    tim = d.get("timings") or {}
    ct = u.get("completion_tokens", 0)
    pt = u.get("prompt_tokens", 0)
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    dec_tps = float(tim.get("predicted_per_second") or (ct / dt if dt > 0 else 0.0))
    has_pad = ("<pad>" in content) or ("<pad>" in json.dumps(tcs))
    return {
        "ok": True,
        "has_pad": has_pad,
        "content": content,
        "tool_calls": tcs,
        "pt": pt,
        "cached": cached,
        "ct": ct,
        "dt": dt,
        "dec_tps": dec_tps,
        "draft_acc": tim.get("draft_n_accepted", 0),
        "draft_n": tim.get("draft_n", 0),
        "win_toks": tim.get("decode_window_tokens", 0),
        "wins": tim.get("decode_windows", 0),
    }


def run_parallel(calls, max_workers: int = 64):
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(req_chat, *c) for c in calls]
        return [f.result() for f in futs]


def main():
    print("=" * 78)
    print("18-EXPERIENCE C=64 HIGH-CONCURRENCY BENCHMARK (24-GROUP CASCADE + ENGRAM)")
    print("=" * 78, flush=True)

    # 1. Warm all 18 distinct 8K experiences (pins all 18 VRAM root prefixes simultaneously!)
    exps = [make_experience_prompt(e) for e in range(18)]
    t0 = time.perf_counter()
    warm = run_parallel(
        [([{"role": "system", "content": exps[e]}, {"role": "user", "content": "Ready?"}], 4, TOOLS) for e in range(18)],
        max_workers=18,
    )
    warm_s = time.perf_counter() - t0
    print(
        f"[1] Warmed 18 distinct 8K experiences in {warm_s:.2f}s | ok={sum(r['ok'] for r in warm)}/18 "
        f"| pt={warm[0]['pt']} | pads={sum(r.get('has_pad', True) for r in warm)}",
        flush=True,
    )

    # 2. C=64 concurrent users spread across ALL 18 experiences (Wave 1 cold Engram, Wave 2 warm Engram!)
    for wave in (1, 2):
        calls = []
        for i in range(64):
            e = i % 18
            calls.append((
                [
                    {"role": "system", "content": exps[e]},
                    {
                        "role": "user",
                        "content": (
                            f"Customer #{wave}-{i}: Summarize our Tier-1 return policy, regional warehouse code, "
                            f"VIP discount, and express shipping policy for EXPERIENCE-{e:02d} in 4 concise bullet points."
                        ),
                    },
                ],
                128,
                TOOLS,
            ))
        t0 = time.perf_counter()
        res = run_parallel(calls, max_workers=64)
        wall = time.perf_counter() - t0
        ok = [r for r in res if r["ok"]]
        pads = sum(1 for r in res if not r["ok"] or r["has_pad"] or len(r["content"].strip()) < 15)
        p50_dec = statistics.median(r["dec_tps"] for r in ok)
        agg = sum(r["ct"] for r in ok) / wall
        cache_pct = statistics.mean(100.0 * r["cached"] / max(1, r["pt"]) for r in ok)
        dl_vals = [r["win_toks"] / max(1, r["wins"]) for r in ok if r["wins"] > 0]
        dl_avg = statistics.mean(dl_vals) if dl_vals else 0.0
        print(
            f"[2] C=64 x 18-Exp QA Wave {wave}: wall={wall:.2f}s | decode p50={p50_dec:.1f} tok/s | "
            f"agg={agg:.0f} tok/s | dl={dl_avg:.2f} | cache={cache_pct:.1f}% | pad_or_bad={pads}/64",
            flush=True,
        )

    # 3. C=64 concurrent tool-calling across ALL 18 experiences!
    tc_calls = []
    for i in range(64):
        e = i % 18
        if i % 2 == 0:
            q = f"User {i}: Find waterproof hiking jackets under ${120 + (i % 6) * 10} in categories outdoor and winter. Call apparel_search now."
        else:
            q = f"User {i}: Find vegetarian dinner recipes with chickpeas and spinach. Call recipe_search now."
        tc_calls.append(([{"role": "system", "content": exps[e]}, {"role": "user", "content": q}], 96, TOOLS))
    t0 = time.perf_counter()
    tc_res = run_parallel(tc_calls, max_workers=64)
    tc_wall = time.perf_counter() - t0
    tc_ok = sum(
        1
        for i, r in enumerate(tc_res)
        if r["ok"]
        and not r["has_pad"]
        and r["tool_calls"]
        and r["tool_calls"][0]["function"]["name"] == ("apparel_search" if i % 2 == 0 else "recipe_search")
    )
    tc_pads = sum(1 for r in tc_res if not r["ok"] or r["has_pad"])
    tc_p50 = statistics.median(r["dec_tps"] for r in tc_res if r["ok"])
    tc_cache = statistics.mean(100.0 * r["cached"] / max(1, r["pt"]) for r in tc_res if r["ok"])
    tc_dl = statistics.mean(r["win_toks"] / max(1, r["wins"]) for r in tc_res if r["ok"] and r["wins"] > 0)
    print(
        f"[3] C=64 x 18-Exp Tool Calling: wall={tc_wall:.2f}s | tool_pass={tc_ok}/64 | "
        f"decode p50={tc_p50:.1f} tok/s | dl={tc_dl:.2f} | cache={tc_cache:.1f}% | pads={tc_pads}/64",
        flush=True,
    )

    # 4. C=1 single-user warm Engram throughput (policy QA + tool call)
    r_solo_qa = req_chat(
        [
            {"role": "system", "content": exps[0]},
            {"role": "user", "content": "Customer solo: Summarize our Tier-1 return policy, regional warehouse code, VIP discount, and express shipping policy for EXPERIENCE-00 in 4 concise bullet points."},
        ],
        128,
        TOOLS,
    )
    r_solo_tc = req_chat(
        [
            {"role": "system", "content": exps[0]},
            {"role": "user", "content": "Solo user: Find waterproof hiking jackets under $140 in categories outdoor and winter. Call apparel_search now."},
        ],
        96,
        TOOLS,
    )
    print(
        f"[4] C=1 Warm Engram @ 8K: QA={r_solo_qa['dec_tps']:.1f} tok/s (dl={r_solo_qa['win_toks']/max(1,r_solo_qa['wins']):.2f}, pad={r_solo_qa['has_pad']}) | "
        f"Tool={r_solo_tc['dec_tps']:.1f} tok/s (dl={r_solo_tc['win_toks']/max(1,r_solo_tc['wins']):.2f}, tc={bool(r_solo_tc['tool_calls'])}, pad={r_solo_tc['has_pad']})",
        flush=True,
    )

    # 5. Option A Live API End-to-End Test (engram_memory=True via /v1/chat/completions)
    sid = f"engram-live-{int(time.time())}"
    # Turn 1: user shares exact facts & tool results
    t1_msgs = [
        {"role": "system", "content": exps[3]},
        {"role": "user", "content": "My order ID is ORD-55901, promo code ALPINE30 (30% off), and budget is $160."},
        {"role": "assistant", "content": "Noted your order ID ORD-55901, 30% promo code ALPINE30, and $160 budget."},
        {"role": "tool", "tool_call_id": "call_1", "content": "apparel_search: SKU-ALP-882 Glacier Shell Jacket $150 in_stock=true WH-03; SKU-ALP-999 Expedition Parka $240 in_stock=true."},
        {"role": "user", "content": "Thanks, I will browse more."},
    ]
    r_t1 = req_chat(t1_msgs, 24, TOOLS, extra={"engram_memory": True, "session_id": sid})
    # Turn 2: simulate compaction (evicts earlier turns!) -> ask for exact SKU + promo calculation + tool call!
    compacted = [
        {"role": "system", "content": exps[3]},
        {"role": "user", "content": "[COMPACTED CONVERSATION SUMMARY] Earlier the user discussed an outerwear order, promo code, budget, and looked at jackets.\n\nCall pick_results with ONLY the in-stock jacket SKU ID under my budget, and mention my order ID ORD-55901 in the reason."},
    ]
    r_t2 = req_chat(compacted, 96, TOOLS, extra={"engram_memory": True, "session_id": sid})
    opt_a_ok = (
        r_t2["ok"]
        and not r_t2["has_pad"]
        and bool(r_t2["tool_calls"])
        and "SKU-ALP-882" in r_t2["tool_calls"][0]["function"]["arguments"]
        and "ORD-55901" in r_t2["tool_calls"][0]["function"]["arguments"]
    )
    print(
        f"[5] Option A Live API (engram_memory=True post-compaction): {'PASS' if opt_a_ok else 'FAIL'} | "
        f"cache={100.0 * r_t2['cached'] / max(1, r_t2['pt']):.1f}% | args={r_t2['tool_calls'][0]['function']['arguments'] if r_t2['tool_calls'] else r_t2['content'][:100]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
