#!/usr/bin/env python3
"""Apples-to-apples A/B benchmark comparing cogitx-speed (MAX 12B QAT) vs Basalt (cspeed 12B QAT).

Evaluates:
  1. Reasoning & accuracy (10 deterministic multi-step math/logic problems, temp=0, thinking=ON)
  2. Production tool-calling reliability (smoke, apparel_search, recipe_search thinking OFF/ON,
     multi-turn grocery_platform_query -> tool result -> final answer, parallel tool calls, PTC run_code)
  3. Single-user decode speed (C=1 @ short + 8K)
  4. Multi-tenant 8-experience growing-context + compaction throughput (C=64: 8K -> 24K -> 24.5K -> compact 16K)
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request


BASE = "http://127.0.0.1:8001/v1"
MODEL = "cogitx-gemma4-12b"


def chat(payload: dict, stream: bool = False, timeout: int = 180) -> dict:
    body = dict(payload)
    body["model"] = MODEL
    body["stream"] = stream
    if stream:
        body.setdefault("stream_options", {"include_usage": True})
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            obj = json.loads(r.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        msg = obj["choices"][0]["message"]
        usage = obj.get("usage") or {}
        return {
            "finish": obj["choices"][0].get("finish_reason"),
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "elapsed_s": dt,
            "ttft_s": dt,
        }

    ttft_s = None
    content, reasoning = [], []
    tcs: dict[int, dict] = {}
    finish = None
    prompt_toks = comp_toks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                prompt_toks = ev["usage"].get("prompt_tokens", prompt_toks)
                comp_toks = ev["usage"].get("completion_tokens", comp_toks)
            chs = ev.get("choices") or []
            if not chs:
                continue
            ch = chs[0]
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            d = ch.get("delta") or {}
            rc = d.get("reasoning_content") or d.get("reasoning") or ""
            ct = d.get("content") or ""
            if (rc or ct or d.get("tool_calls")) and ttft_s is None:
                ttft_s = time.perf_counter() - t0
            if rc:
                reasoning.append(rc)
            if ct:
                content.append(ct)
            for tc in (d.get("tool_calls") or []):
                idx = tc.get("index", 0)
                e = tcs.setdefault(idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    e["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    e["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    e["function"]["arguments"] += fn["arguments"]
    dt = time.perf_counter() - t0
    return {
        "finish": finish,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": [tcs[k] for k in sorted(tcs)],
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "elapsed_s": dt,
        "ttft_s": ttft_s if ttft_s is not None else dt,
    }


def parse_args(tc: dict) -> dict | None:
    try:
        raw = tc["function"]["arguments"]
        return raw if isinstance(raw, dict) else json.loads(raw)
    except Exception:
        return None


def test_tool_calling() -> tuple[int, int, list[str]]:
    passed = 0
    total = 0
    notes: list[str] = []

    def check(name: str, ok: bool, detail: str = ""):
        nonlocal passed, total
        total += 1
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        line = f"  [{status}] {name}" + (f" ({detail})" if detail else "")
        print(line, flush=True)
        notes.append(line)

    # 1. Smoke (no reasoning field, max_tokens=16)
    r = chat({"messages": [{"role": "user", "content": "Reply with exactly COGITX_SPEED_OK"}],
              "temperature": 0, "max_tokens": 16})
    check("smoke_no_thinking", "COGITX_SPEED_OK" in r["content"], f"content={r['content']!r}")

    # 2. apparel_search (array of strings + streaming + reasoning enabled)
    apparel_tools = [{
        "type": "function",
        "function": {
            "name": "apparel_search",
            "description": "Search men's and women's apparel products.",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                    "answer_type": {"type": "string", "enum": ["list", "detail"]},
                    "reason": {"type": "string"},
                    "request": {"type": "string"},
                },
                "required": ["queries", "answer_type", "reason"],
                "additionalProperties": False,
            },
        },
    }]
    r = chat({
        "messages": [
            {"role": "system", "content": "You are an apparel shopping assistant. Always call apparel_search to find products."},
            {"role": "user", "content": "Find me a men's packable rain jacket in size M that is breathable and quick-dry."},
        ],
        "tools": apparel_tools,
        "reasoning": {"enabled": True},
        "temperature": 0,
        "max_tokens": 1024,
    }, stream=True)
    ok2 = False
    det2 = f"finish={r['finish']} n_tc={len(r['tool_calls'])}"
    if r["tool_calls"]:
        a = parse_args(r["tool_calls"][0])
        ok2 = bool(a and isinstance(a.get("queries"), list) and len(a["queries"]) >= 1 and a.get("answer_type"))
        det2 = f"args={json.dumps(a)[:140]}"
    check("apparel_search_stream_think", ok2, det2)

    # 3. recipe_search (nested array of objects + avoid array, thinking OFF)
    recipe_tools = [{
        "type": "function",
        "function": {
            "name": "recipe_search",
            "description": "Search recipes matching user ingredients and constraints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "avoid": {"type": "array", "items": {"type": "string"}},
                    "answer_type": {"type": "string", "enum": ["ideas", "recipe"]},
                    "requirements": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "q": {"type": "string"},
                                "meal_type": {"type": "string"},
                                "diets": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["q"],
                        },
                    },
                },
                "required": ["avoid", "answer_type", "requirements"],
                "additionalProperties": False,
            },
        },
    }]
    r = chat({
        "messages": [
            {"role": "system", "content": "You are a culinary assistant. Always call recipe_search with requirements."},
            {"role": "user", "content": "I have cauliflower, soya, carrots and potatoes. Give me vegetarian dinner ideas. Avoid peanuts."},
        ],
        "tools": recipe_tools,
        "temperature": 0,
        "max_tokens": 512,
    }, stream=True)
    ok3 = False
    det3 = f"finish={r['finish']} n_tc={len(r['tool_calls'])}"
    if r["tool_calls"]:
        a = parse_args(r["tool_calls"][0])
        reqs = a.get("requirements") if isinstance(a, dict) else None
        ok3 = bool(isinstance(reqs, list) and len(reqs) >= 1 and isinstance(reqs[0], dict) and reqs[0].get("q"))
        det3 = f"args={json.dumps(a)[:150]}"
    check("recipe_search_nested_objects_no_think", ok3, det3)

    # 4. recipe_search (thinking ON)
    r = chat({
        "messages": [
            {"role": "system", "content": "You are a culinary assistant. Always call recipe_search with requirements."},
            {"role": "user", "content": "I have cauliflower, soya, carrots and potatoes. Give me vegetarian dinner ideas. Avoid peanuts."},
        ],
        "tools": recipe_tools,
        "reasoning": {"enabled": True},
        "temperature": 0,
        "max_tokens": 1024,
    }, stream=True)
    ok4 = False
    det4 = f"finish={r['finish']} n_tc={len(r['tool_calls'])} rsn={len(r['reasoning'])}"
    if r["tool_calls"]:
        a = parse_args(r["tool_calls"][0])
        reqs = a.get("requirements") if isinstance(a, dict) else None
        ok4 = bool(isinstance(reqs, list) and len(reqs) >= 1 and isinstance(reqs[0], dict) and reqs[0].get("q") and len(r["reasoning"]) > 10)
        det4 = f"rsn={len(r['reasoning'])} args={json.dumps(a)[:130]}"
    check("recipe_search_nested_objects_think", ok4, det4)

    # 5. Multi-turn grocery tool call -> tool result -> exact arithmetic answer
    groc_tools = [{
        "type": "function",
        "function": {
            "name": "grocery_platform_query",
            "description": "Search grocery catalog.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["query", "reason"],
                "additionalProperties": False,
            },
        },
    }]
    msgs = [
        {"role": "system", "content": "You are a grocery assistant. Call grocery_platform_query to look up prices before answering."},
        {"role": "user", "content": "Look up organic milk and tell me the exact total for 2 gallons."},
    ]
    r1 = chat({"messages": msgs, "tools": groc_tools, "reasoning": {"enabled": True}, "temperature": 0, "max_tokens": 512}, stream=True)
    ok5 = False
    det5 = f"t1 finish={r1['finish']} n_tc={len(r1['tool_calls'])}"
    if r1["tool_calls"]:
        tc = r1["tool_calls"][0]
        msgs.append({"role": "assistant", "content": r1["content"] or None, "tool_calls": [tc]})
        msgs.append({"role": "tool", "tool_call_id": tc["id"] or "call_1",
                     "content": json.dumps({"products": [{"product_id": "m1", "name": "Organic Whole Milk 1 Gal", "price": 4.49}]})})
        r2 = chat({"messages": msgs, "tools": groc_tools, "reasoning": {"enabled": True}, "temperature": 0, "max_tokens": 512}, stream=True)
        ok5 = ("8.98" in r2["content"]) and (r2["finish"] == "stop")
        det5 = f"t2 content={r2['content'][:120]!r}"
    check("multi_turn_tool_and_math", ok5, det5)

    # 6. Parallel tool calls (2 calls in 1 turn)
    r = chat({
        "messages": [
            {"role": "system", "content": "Always issue separate parallel tool calls for distinct products in a single turn."},
            {"role": "user", "content": "Search separately for 'oat milk' and 'sourdough bread' in parallel using grocery_platform_query."},
        ],
        "tools": groc_tools,
        "temperature": 0,
        "max_tokens": 512,
    }, stream=True)
    ok6 = len(r["tool_calls"]) >= 2 and all(parse_args(tc) and parse_args(tc).get("query") for tc in r["tool_calls"])
    check("parallel_tool_calls", ok6, f"n_tc={len(r['tool_calls'])} names={[t['function']['name'] for t in r['tool_calls']]}")

    # 7. PTC run_code (TypeScript code with quotes, braces, newlines inside string arg)
    ptc_tools = [{
        "type": "function",
        "function": {
            "name": "run_code",
            "description": "Execute a TypeScript program using tools.grocery_platform_query.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }]
    r = chat({
        "messages": [
            {"role": "system", "content": "Use run_code to write a TypeScript snippet calling tools.grocery_platform_query({query: ..., reason: ...})."},
            {"role": "user", "content": 'Search for "organic oats" and filter items under $5 using run_code.'},
        ],
        "tools": ptc_tools,
        "tool_choice": "required",
        "reasoning": {"enabled": True},
        "temperature": 0,
        "max_tokens": 768,
    }, stream=True)
    ok7 = False
    det7 = f"finish={r['finish']} n_tc={len(r['tool_calls'])}"
    if r["tool_calls"]:
        a = parse_args(r["tool_calls"][0])
        code = (a or {}).get("code", "")
        ok7 = bool(isinstance(code, str) and "organic oats" in code.lower() and "{" in code)
        det7 = f"code_len={len(code)} preview={code[:90]!r}"
    check("ptc_run_code_multiline_quotes", ok7, det7)

    return passed, total, notes


REASONING_TASKS = [
    ("A store sells apples at $1.35 each and pears at $1.80 each. Maya buys 7 apples and 5 pears, and has a 10% off coupon applied to the total. What is the exact final price in dollars? End with ANSWER: <number>.", "16.605"),
    ("What is the sum of all prime numbers strictly between 20 and 50? End with ANSWER: <number>.", "251"),
    ("A train leaves Station A at 08:15 traveling at 72 km/h. A second train leaves Station A at 09:00 on a parallel track traveling at 96 km/h in the same direction. How many minutes after 09:00 does the second train catch up to the first? End with ANSWER: <number>.", "135"),
    ("If 3x + 2y = 31 and 5x - y = 26, what is the value of x * y? End with ANSWER: <number>.", "30"),
    ("A rectangular tank is 1.5 m long, 0.8 m wide, and 0.6 m high. Water is pumped in at 18 liters per minute. How many minutes does it take to fill the tank to 75% capacity? End with ANSWER: <number>.", "30"),
    ("How many distinct 4-letter strings can be formed from the letters of the word 'NOON'? End with ANSWER: <number>.", "6"),
    ("A grocery cart has 4 items costing $3.49, $6.25, $2.80, and $7.46. Sales tax of 8.5% applies only to the $6.25 item (the rest are tax-exempt food). What is the total rounded to 2 decimal places? End with ANSWER: <number>.", "20.53"),
    ("In a tournament of 12 teams, every team plays every other team twice (home and away). How many total games are played? End with ANSWER: <number>.", "132"),
    ("Find the remainder when 7^100 is divided by 5. End with ANSWER: <number>.", "1"),
    ("A worker completes a job in 12 hours alone. A second worker completes the same job in 18 hours alone. If they work together for 4 hours, then the first worker leaves, how many additional hours does the second worker need to finish? End with ANSWER: <number>.", "8"),
]


def test_reasoning() -> tuple[int, int, float]:
    passed = 0
    tps_list = []
    for i, (q, expected) in enumerate(REASONING_TASKS, 1):
        r = chat({
            "messages": [{"role": "user", "content": q}],
            "reasoning": {"enabled": True},
            "temperature": 0,
            "max_tokens": 1536,
        }, stream=True)
        txt = r["content"]
        m = re.findall(r"ANSWER:\s*\$?\s*([0-9]+(?:\.[0-9]+)?)", txt)
        got = m[-1] if m else ""
        try:
            ok = bool(got) and abs(float(got) - float(expected)) < 1e-3
        except Exception:
            ok = False
        if ok:
            passed += 1
        dec_s = max(0.05, r["elapsed_s"] - r["ttft_s"])
        tps = r["completion_tokens"] / dec_s if r["completion_tokens"] else 0.0
        if tps > 0:
            tps_list.append(tps)
        print(f"  [{'PASS' if ok else 'FAIL'}] Q{i:02d} expected={expected} got={got!r} tok={r['completion_tokens']} dec={tps:.1f} tok/s", flush=True)
    return passed, len(REASONING_TASKS), (statistics.mean(tps_list) if tps_list else 0.0)


def test_single_user_speed() -> dict:
    # Short context C=1 (no thinking, 256 tokens)
    r_short = chat({
        "messages": [{"role": "user", "content": "Write a detailed 300-word explanation of how GPU tensor cores accelerate matrix multiplication."}],
        "temperature": 0,
        "max_tokens": 256,
    }, stream=True)
    dec_short = max(0.05, r_short["elapsed_s"] - r_short["ttft_s"])
    tps_short = (r_short["completion_tokens"] - 1) / dec_short if r_short["completion_tokens"] > 1 else 0.0

    # 8K context C=1 (2 runs: warm + cached)
    filler = "\n".join(f"[SKU-{i:04d}] item=OrganicProduct{i} aisle=A{i%18+1:02d} price=${1.50+(i%90)/10:.2f} stock=42" for i in range(280))
    msgs_8k = [{"role": "system", "content": filler}, {"role": "user", "content": "Summarize the inventory format and write 250 words about optimizing cold-chain grocery logistics."}]
    _ = chat({"messages": msgs_8k, "temperature": 0, "max_tokens": 16}, stream=True)
    r_8k = chat({"messages": msgs_8k, "temperature": 0, "max_tokens": 256}, stream=True)
    dec_8k = max(0.05, r_8k["elapsed_s"] - r_8k["ttft_s"])
    tps_8k = (r_8k["completion_tokens"] - 1) / dec_8k if r_8k["completion_tokens"] > 1 else 0.0
    print(f"  [C=1 short] prompt={r_short['prompt_tokens']} comp={r_short['completion_tokens']} TTFT={r_short['ttft_s']*1000:.0f}ms decode={tps_short:.1f} tok/s", flush=True)
    print(f"  [C=1 @8K  ] prompt={r_8k['prompt_tokens']} comp={r_8k['completion_tokens']} TTFT={r_8k['ttft_s']*1000:.0f}ms decode={tps_8k:.1f} tok/s", flush=True)
    return {"short_tps": tps_short, "short_ttft_ms": r_short["ttft_s"] * 1000, "ctx8k_tps": tps_8k, "ctx8k_ttft_ms": r_8k["ttft_s"] * 1000}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--skip-c64", action="store_true")
    args = ap.parse_args()

    print(f"================ A/B BENCHMARK: {args.label} ================", flush=True)
    print("\n--- 1. Production Tool-Calling Suite (7 tests) ---", flush=True)
    tc_pass, tc_tot, _ = test_tool_calling()
    print(f"  TOOL CALLING SCORE: {tc_pass}/{tc_tot}", flush=True)

    print("\n--- 2. Reasoning & Math Accuracy Suite (10 problems, thinking=ON) ---", flush=True)
    r_pass, r_tot, r_tps = test_reasoning()
    print(f"  REASONING SCORE: {r_pass}/{r_tot} (avg decode {r_tps:.1f} tok/s)", flush=True)

    print("\n--- 3. Single-User Decode Speed (C=1, 256 tokens) ---", flush=True)
    spd = test_single_user_speed()

    if not args.skip_c64:
        print("\n--- 4. Multi-Tenant 8-Experience C=64 Growing Context + Compaction ---", flush=True)
        subprocess.run([
            sys.executable,
            "/root/cspeed/benchmarks/paged-kv/bench_8exp_growing_124k.py",
            "--url", BASE,
            "--model", MODEL,
            "--experiences", "8",
            "--concurrency", "64",
            "--base-tokens", "8000",
            "--stages", "8000,24000,24500",
            "--compact-to", "16000",
            "--max-tokens", "128",
            "--post-compact-turn",
            "--session-prefix", f"ab-{args.label}",
        ], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
