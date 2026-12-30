#!/usr/bin/env python3
"""8-Experience DeepSeek-Harness Multi-Turn Growing Context (8K -> 124K -> Compact) Benchmark.

Simulates production multi-tenant agentic traffic:
  - 8 distinct experiences (each with its own ~8K-token system prompt + tool definitions)
  - C concurrent users (default 64 = 8 users per experience)
  - Each user maintains their own unique multi-turn conversation (tool calls + tool results +
    assistant turns) growing from 8K -> 32K -> 64K -> 124K, then compacts back to ~16K
    (8K experience prefix + 8K compacted summary) and continues chatting.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import time
import urllib.request


EXPERIENCES = [
    ("grocery_search", "catalog_search, filter_aisle, check_stock, rank_items, get_nutrition"),
    ("cart_builder", "cart_add, cart_remove, apply_coupon, estimate_tax, validate_substitution"),
    ("meal_planner", "plan_week, fetch_recipe, scale_ingredients, check_allergens, cost_breakdown"),
    ("order_support", "lookup_order, track_courier, issue_refund, reschedule_slot, escalate_ticket"),
    ("promo_engine", "list_deals, stack_offers, verify_loyalty, clip_digital_coupon, price_match"),
    ("inventory_ops", "query_store_sku, forecast_demand, audit_shrink, reorder_pallet, check_coldchain"),
    ("catalog_audit", "inspect_upc, verify_label, normalize_unit, detect_duplicate, patch_metadata"),
    ("store_routing", "pick_path, batch_totes, assign_shopper, balance_waves, verify_staging"),
]


def make_experience_prefix(exp_idx: int, target_tokens: int = 8000) -> str:
    name, tools = EXPERIENCES[exp_idx % len(EXPERIENCES)]
    header = (
        f"# CogitX Production Experience #{exp_idx}: {name}\n"
        f"You are operating inside the DeepSeek agentic tool-calling harness for domain `{name}`.\n"
        f"Available tools: {tools}.\n"
        f"Follow strict JSON schema validation, cite exact policy codes, and keep answers concise.\n\n"
    )
    # ~127 Gemma-4 tokens per tool/policy block -> ~63 blocks ~= 8,000 tokens
    n_blocks = max(12, int(target_tokens / 127))
    blocks = []
    for i in range(n_blocks):
        blocks.append(
            f"## [{name.upper()}_SPEC_{i:03d}] Tool Contract & Policy Rule {i}\n"
            f"- tool_id: `{name}.op_{i % 24:02d}` | version: `v{exp_idx + 1}.{i % 7}` | sla_ms: {80 + (i % 9) * 15}\n"
            f"- schema: `{{\"store_id\": int, \"tenant\": \"{name}\", \"sku\": str, \"qty\": int, \"flags\": [\"strict\", \"exp_{exp_idx}\"]}}`\n"
            f"- invariant: validate inventory snapshot epoch >= {1000 + i * 3}, enforce dietary & regional rules for cluster {name}-{i % 16:02d}.\n"
        )
    return header + "\n".join(blocks)


def make_unique_turn_block(user_id: int, exp_idx: int, turn_idx: int, target_tokens: int) -> tuple[str, str]:
    """Generate a unique per-user turn (user+tool observation payload) of ~target_tokens."""
    name, _ = EXPERIENCES[exp_idx % len(EXPERIENCES)]
    # ~72 Gemma-4 tokens per observation line
    n_lines = max(4, int(target_tokens / 72))
    lines = [
        f"[u{user_id:02d}|exp{exp_idx}|turn{turn_idx}|row{j:04d}] "
        f"tool_result({name}.op_{(user_id + j) % 24:02d}): sku=SKU-{user_id:02d}{turn_idx:02d}{j:04d} "
        f"price=${1.25 + ((user_id * 7 + j * 13 + turn_idx * 3) % 900) / 100:.2f} "
        f"qty={(user_id + j + turn_idx) % 40 + 1} aisle=A{(j + user_id) % 18 + 1:02d} status=verified"
        for j in range(n_lines)
    ]
    user_msg = (
        f"Turn {turn_idx} for user {user_id} ({name}): process the following unique tool observations "
        f"and summarize top anomalies + recommended action in 3 concise bullet points:\n"
        + "\n".join(lines)
    )
    asst_msg = (
        f"Processed user {user_id} turn {turn_idx} ({n_lines} records in {name}): "
        f"verified SKU-{user_id:02d}{turn_idx:02d}0000..{n_lines-1:04d}, flagged aisle A{(user_id % 18) + 1:02d}, ready for next tool call."
    )
    return user_msg, asst_msg


def gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def send_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    session_id: str | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json", "Authorization": "Bearer local"}
    if session_id:
        headers["X-Session-Id"] = session_id
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    ttft_s = None
    prompt_toks = 0
    cached_toks = 0
    comp_toks = 0
    text_parts: list[str] = []
    ok = True
    err = ""
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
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
                c = delta.get("content") or delta.get("reasoning_content") or ""
                if c:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    text_parts.append(c)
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
        "user_tps": (comp_toks - 1) / decode_s if comp_toks > 1 else (comp_toks / decode_s if comp_toks > 0 else 0.0),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "text": "".join(text_parts),
    }


def run_stage(
    label: str,
    base_url: str,
    model: str,
    user_histories: list[list[dict]],
    max_tokens: int,
    session_ids: list[str | None] | None = None,
) -> dict:
    t0 = time.perf_counter()
    sids = session_ids or [None] * len(user_histories)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(user_histories)) as ex:
        futs = [
            ex.submit(send_chat, base_url, model, msgs, max_tokens, sid)
            for msgs, sid in zip(user_histories, sids)
        ]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    ok_res = [r for r in res if r["ok"]]
    fails = [r["err"] for r in res if not r["ok"]]
    tot_comp = sum(r["completion_tokens"] for r in ok_res)
    tot_prompt = sum(r["prompt_tokens"] for r in ok_res)
    tot_cached = sum(r["cached_tokens"] for r in ok_res)
    ttfts = [r["ttft_ms"] for r in ok_res]
    utps = [r["user_tps"] for r in ok_res]
    ctxs = [r["prompt_tokens"] for r in ok_res]
    min_ttft_s = (min(ttfts) / 1000.0) if ttfts else 0.0
    agg_decode = tot_comp / max(0.05, wall_s - min_ttft_s)
    vram = gpu_vram_mib()
    print(
        f"  [{label:<14}] ok={len(ok_res)}/{len(res)} ctx_p50={pct(ctxs, 50):,.0f} wall={wall_s:.2f}s | "
        f"user_tps mean={statistics.mean(utps) if utps else 0:.1f} p50={pct(utps, 50):.1f} min={min(utps) if utps else 0:.1f} | "
        f"agg_dec={agg_decode:.1f} tok/s | TTFT p50={pct(ttfts, 50):.0f}ms p95={pct(ttfts, 95):.0f}ms | "
        f"cached={(100.0 * tot_cached / tot_prompt) if tot_prompt else 0:.1f}% | VRAM={vram}MiB"
        + (f" | err={fails[0][:60]}" if fails else ""),
        flush=True,
    )
    return {
        "label": label,
        "ok": len(ok_res),
        "total": len(res),
        "ctx_p50": pct(ctxs, 50),
        "wall_s": wall_s,
        "user_tps_mean": statistics.mean(utps) if utps else 0.0,
        "user_tps_p50": pct(utps, 50),
        "user_tps_min": min(utps) if utps else 0.0,
        "agg_decode": agg_decode,
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": pct(ttfts, 95),
        "cached_pct": (100.0 * tot_cached / tot_prompt) if tot_prompt else 0.0,
        "vram_mib": vram,
        "replies": [r["text"] for r in res],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="cogitx-gemma4-12b")
    ap.add_argument("--experiences", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--base-tokens", type=int, default=8000)
    ap.add_argument("--stages", default="8000,32000,64000,124000")
    ap.add_argument("--compact-to", type=int, default=16000)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--session-prefix", default=f"bench-{int(time.time()) % 100000}")
    ap.add_argument("--no-session-id", action="store_true")
    ap.add_argument("--post-compact-turn", action="store_true")
    args = ap.parse_args()

    stage_targets = [int(x.strip()) for x in args.stages.split(",") if x.strip()]
    print(f"=== 8-Experience DeepSeek-Harness Growing Context Benchmark ===", flush=True)
    print(f"  url={args.url} model={args.model} experiences={args.experiences} C={args.concurrency} "
          f"base={args.base_tokens} stages={stage_targets} -> compact({args.compact_to}) max_tokens={args.max_tokens}",
          flush=True)

    # 1. Warm all 8 distinct ~8K experience system+tool prefixes into VRAM root cache
    exp_prefixes = [make_experience_prefix(e, args.base_tokens) for e in range(args.experiences)]
    print(f"  [warm] warming {args.experiences} distinct ~{args.base_tokens}-tok experience prefixes...", flush=True)
    warm_t0 = time.perf_counter()
    warm_ctxs = []
    for e in range(args.experiences):
        r = send_chat(
            args.url,
            args.model,
            [{"role": "system", "content": exp_prefixes[e]}, {"role": "user", "content": "Acknowledge readiness in one word."}],
            max_tokens=8,
        )
        warm_ctxs.append(r["prompt_tokens"])
        if not r["ok"]:
            print(f"    WARN warm exp {e} failed: {r['err']}", flush=True)
    print(f"  [warm] {args.experiences} roots pinned in {time.perf_counter() - warm_t0:.2f}s (prompt tokens: {min(warm_ctxs)}..{max(warm_ctxs)})", flush=True)

    # Maintain per-user growing conversation history (system prompt + unique turns)
    histories: list[list[dict]] = [
        [{"role": "system", "content": exp_prefixes[u % args.experiences]}]
        for u in range(args.concurrency)
    ]
    session_ids: list[str | None] = [
        None if args.no_session_id else f"{args.session_prefix}-u{u:02d}"
        for u in range(args.concurrency)
    ]
    current_approx = [args.base_tokens for _ in range(args.concurrency)]

    for s_idx, target in enumerate(stage_targets):
        # Append unique per-user turn(s) to grow from current_approx -> target
        delta_nom = max(256, target - current_approx[0])
        for u in range(args.concurrency):
            delta = max(256, target - current_approx[u])
            umsg, _ = make_unique_turn_block(u, u % args.experiences, s_idx + 1, delta)
            histories[u].append({"role": "user", "content": umsg})
            current_approx[u] = target
        k_str = f"{target / 1000:.1f}K" if target % 1000 else f"{target // 1000}K"
        prefix = "turn" if (s_idx > 0 and delta_nom <= 1024) else "grow"
        res = run_stage(f"{prefix}_{k_str}", args.url, args.model, histories, args.max_tokens, session_ids)
        # Append the exact generated assistant turn so the next turn hits 100% of prior multi-turn KV cache!
        for u in range(args.concurrency):
            reply = res["replies"][u] or "Acknowledged."
            histories[u].append({"role": "assistant", "content": reply})
        if res["ok"] < args.concurrency:
            print("  Stopping early due to request failures.", flush=True)
            return 1

    # Compaction stage: each user compacts 124K history down to 8K experience system+tools + unique compacted summary!
    compacted_histories: list[list[dict]] = []
    for u in range(args.concurrency):
        exp_i = u % args.experiences
        comp_delta = max(512, args.compact_to - args.base_tokens)
        cmsg, _ = make_unique_turn_block(u, exp_i, 99, comp_delta)
        compacted_histories.append([
            {"role": "system", "content": exp_prefixes[exp_i]},
            {"role": "user", "content": "[COMPACTED SESSION SUMMARY]\n" + cmsg},
        ])
    comp_res = run_stage(
        f"compact_{args.compact_to // 1000}K",
        args.url,
        args.model,
        compacted_histories,
        args.max_tokens,
        session_ids,
    )
    if args.post_compact_turn and comp_res["ok"] == args.concurrency:
        for u in range(args.concurrency):
            reply = comp_res["replies"][u] or "Acknowledged."
            compacted_histories[u].append({"role": "assistant", "content": reply})
            umsg, _ = make_unique_turn_block(u, u % args.experiences, 100, 300)
            compacted_histories[u].append({"role": "user", "content": umsg})
        run_stage(
            f"post_cmp_{args.compact_to // 1000}K",
            args.url,
            args.model,
            compacted_histories,
            args.max_tokens,
            session_ids,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
