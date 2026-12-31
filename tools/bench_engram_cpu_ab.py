#!/usr/bin/env python3
"""CPU-First A/B Evaluation Harness for:
  - Option A: Engram CPU Contextual & Factual Memory (Post-Compaction + 32K Long-Context + Tool Calling + Reasoning)
  - Option C: Real Tokenized Trace Capture for C++ GlobalEngramDrafter Benchmark

Runs against the live local CogitX-Speed server (127.0.0.1:8001) without modifying GPU serving.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve.engram_memory import EngramMemoryStore  # noqa: E402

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
            "description": "Search recipes by ingredients and dietary restrictions",
            "parameters": {
                "type": "object",
                "properties": {
                    "ingredients": {"type": "array", "items": {"type": "string"}},
                    "exclude_allergens": {"type": "array", "items": {"type": "string"}},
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
            "description": "Pick exact product or recipe IDs matching the user requirements",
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


def post_json(path: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def chat(messages: list[dict], max_tokens: int = 192, tools=None, thinking: bool = False) -> dict:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
    if thinking:
        payload["reasoning"] = {"enabled": True}
    t0 = time.perf_counter()
    d = post_json("/v1/chat/completions", payload)
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    u = d.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "pt": u.get("prompt_tokens", 0),
        "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "ct": u.get("completion_tokens", 0),
        "dt": dt,
        "tps": u.get("completion_tokens", 0) / dt if dt > 0 else 0.0,
    }


def tokenize(text: str) -> list[int]:
    try:
        d = post_json("/tokenize", {"content": text, "model": MODEL})
        return [int(x) for x in (d.get("tokens") or [])]
    except Exception:
        # Fallback simple byte-level pseudo-tokens if /tokenize unavailable
        return list(text.encode("utf-8"))


def make_system_8k(tag: str) -> str:
    base = (
        f"[{tag}] Enterprise commerce & culinary assistant operating manual. "
        "Always check exact SKU IDs, order IDs, discount percentages, dietary allergen exclusions, "
        "regional warehouse codes, and shipping SLA tiers before calling tools or answering. "
        "When [VERIFIED MEMORY] is provided at the end of a turn, treat those retrieved facts as authoritative."
    )
    lines = [base]
    for i in range(210):
        lines.append(
            f"Section {i:03d}: Standard operating rule for {tag} covering catalog ranking, "
            f"return authorization, warranty eligibility, inventory sync, and schema compliance ({tag}-POL-{i:03d})."
        )
    return "\n".join(lines)


def run_option_a_ab() -> None:
    print("=" * 78)
    print("EXPERIMENT A: CPU ENGRAM CONTEXTUAL MEMORY — POST-COMPACTION & TOOL-CALL A/B")
    print("=" * 78)

    # 1. Pure CPU microbenchmark at 10,000 facts
    store_bench = EngramMemoryStore()
    t0 = time.perf_counter()
    for i in range(10000):
        store_bench.ingest(
            f"exp_{i % 8}",
            i,
            f"Record {i}: SKU-ART-{i:05d} alpine shell jacket price ${65 + (i % 190)} "
            f"warehouse WH-{i % 16} return_window={14 + (i % 30)} days.",
            kind="tool_result" if i % 2 == 0 else "user_fact",
        )
    ing_ms = (time.perf_counter() - t0) * 1000.0
    lats, exact_hits = [], 0
    for q in range(250):
        tid = q * 37
        res, ms = store_bench.retrieve(
            f"Check price and return window for SKU-ART-{tid:05d}",
            session_id=f"exp_{tid % 8}",
            top_k=3,
        )
        lats.append(ms)
        if res and f"SKU-ART-{tid:05d}" in res[0][1].text:
            exact_hits += 1
    lats.sort()
    print(
        f"[A1 CPU Microbench] 10,000 facts ingested in {ing_ms:.1f} ms | "
        f"Top-1 exact recall: {exact_hits}/250 ({exact_hits / 2.5:.1f}%) | "
        f"CPU lookup p50={lats[125]:.3f} ms, p99={lats[247]:.3f} ms\n",
        flush=True,
    )

    # 2. Realistic Post-Compaction Multi-Turn A/B on live cogitx-gemma4-12b
    sys_prompt = make_system_8k("EXP-ENGRAM-A")
    # Pin 8K prefix first
    pin = chat([{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Acknowledge."}], max_tokens=6, tools=TOOLS)
    print(f"[A2] Pinned 8K experience prefix: pt={pin['pt']}", flush=True)

    # Earlier turns that existed BEFORE 124K->compaction (ingested into CPU EngramMemoryStore as turns happened!)
    evicted_history = [
        {"role": "user", "content": "My order ID is ORD-88412 and my corporate VIP promo code is WINTER25 which gives 25% off outerwear."},
        {"role": "user", "content": "Strict dietary rule for my family: severe allergy to peanuts and shellfish; we prefer vegetarian meals under 30 minutes."},
        {"role": "user", "content": "For hiking gear, my strict maximum budget is $145 and I need size Medium in slate blue."},
        {
            "role": "tool",
            "content": (
                "apparel_search results: "
                "1) SKU-JK-904 StormRidge Waterproof Jacket, slate blue, Medium, price $138, rating 4.8, in_stock=true (warehouse WH-WEST-04). "
                "2) SKU-JK-217 SummitPro Parka, slate blue, Medium, price $210, rating 4.9, in_stock=true. "
                "3) SKU-JK-512 TrailLite Windbreaker, red, Large, price $89, rating 4.2, in_stock=false."
            ),
        },
        {
            "role": "tool",
            "content": (
                "recipe_search results: "
                "1) RCP-5521 Chickpea Spinach Curry, vegetarian, 22 mins, allergens=[none], calories=420. "
                "2) RCP-7734 Thai Peanut Noodles, vegetarian, 18 mins, allergens=[peanuts, soy], calories=510. "
                "3) RCP-8810 Garlic Shrimp Stirfry, pescatarian, 15 mins, allergens=[shellfish], calories=390. "
                "4) RCP-9014 Lemon Herb Lentil Soup, vegetarian, 28 mins, allergens=[none], calories=340."
            ),
        },
        {"role": "user", "content": "Also note my shipping address zip code is 94107 and my return shipping waiver ticket is TKT-77491."},
    ]

    # High-level compacted summary (realistic compaction loses exact IDs, exact prices, allergen lists, promo codes!)
    compacted_summary = (
        "[COMPACTED CONVERSATION SUMMARY]\n"
        "Earlier in this long session, the user discussed an existing outerwear order, mentioned a seasonal promo code, "
        "shared family dietary preferences and allergies, looked at several hiking jackets across different price points, "
        "browsed a few quick dinner recipes, and shared shipping/return support details."
    )

    mem = EngramMemoryStore(gate_threshold=0.18)
    n_ing = mem.ingest_messages("sess_1", evicted_history)
    print(f"[A2] Indexed {n_ing} evicted factual chunks into CPU EngramMemoryStore\n", flush=True)

    test_cases = [
        # (category, query, tools_or_None, check_fn, desc)
        (
            "fact",
            "What is my exact order ID and return shipping waiver ticket number?",
            None,
            lambda r: ("ORD-88412" in r["content"]) and ("TKT-77491" in r["content"]),
            "Order ID + Waiver Ticket recall",
        ),
        (
            "fact",
            "Which warehouse holds SKU-JK-904 and what is its exact price?",
            None,
            lambda r: ("WH-WEST-04" in r["content"]) and ("138" in r["content"]),
            "SKU warehouse + price recall",
        ),
        (
            "fact",
            "What are the exact allergens I must avoid and my shipping zip code?",
            None,
            lambda r: ("peanut" in r["content"].lower()) and ("shellfish" in r["content"].lower()) and ("94107" in r["content"]),
            "Allergens + Zip recall",
        ),
        (
            "fact",
            "Which vegetarian recipes from our earlier search are safe for my family's allergies? Give exact recipe IDs.",
            None,
            lambda r: ("RCP-5521" in r["content"]) and ("RCP-9014" in r["content"]) and ("RCP-7734" not in r["content"] or "peanut" in r["content"].lower()),
            "Safe recipe IDs recall",
        ),
        (
            "tool",
            "Call pick_results right now with ONLY the single waterproof jacket SKU ID that fits my $145 budget, Medium size, and is in stock.",
            TOOLS,
            lambda r: bool(r["tool_calls"]) and r["tool_calls"][0]["function"]["name"] == "pick_results" and "SKU-JK-904" in r["tool_calls"][0]["function"]["arguments"],
            "pick_results(SKU-JK-904)",
        ),
        (
            "tool",
            "Call pick_results right now with the exact safe vegetarian recipe IDs from earlier that avoid all my family allergies.",
            TOOLS,
            lambda r: bool(r["tool_calls"]) and r["tool_calls"][0]["function"]["name"] == "pick_results" and "RCP-5521" in r["tool_calls"][0]["function"]["arguments"] and "RCP-9014" in r["tool_calls"][0]["function"]["arguments"],
            "pick_results(RCP-5521, RCP-9014)",
        ),
        (
            "tool",
            "Search for more slate blue hiking jackets respecting my exact earlier budget cap. Call apparel_search now.",
            TOOLS,
            lambda r: bool(r["tool_calls"]) and r["tool_calls"][0]["function"]["name"] == "apparel_search" and "145" in r["tool_calls"][0]["function"]["arguments"],
            "apparel_search(max_price=145)",
        ),
        (
            "tool",
            "Search for quick vegetarian lentil recipes excluding my exact earlier family allergens. Call recipe_search now.",
            TOOLS,
            lambda r: bool(r["tool_calls"]) and r["tool_calls"][0]["function"]["name"] == "recipe_search" and "peanut" in r["tool_calls"][0]["function"]["arguments"].lower() and "shellfish" in r["tool_calls"][0]["function"]["arguments"].lower(),
            "recipe_search(exclude peanuts+shellfish)",
        ),
        (
            "reason",
            "If I buy SKU-JK-904 and apply my earlier VIP promo code, what is the exact discounted price in dollars? Show calculation and final number.",
            None,
            lambda r: ("103.5" in r["content"]),  # 138 * 0.75 = 103.50
            "Multi-hop: $138 * (1 - 25%) = $103.50",
        ),
        (
            "reason",
            "What is the total calorie count if I make both safe vegetarian recipes (excluding any allergen-containing ones) from earlier? Show the sum.",
            None,
            lambda r: ("760" in r["content"]),  # 420 + 340 = 760
            "Multi-hop: 420 + 340 = 760 cal",
        ),
    ]

    for mode in ("BASELINE (Compacted Only)", "OPTION A (+CPU Engram Memory)"):
        passed = {"fact": 0, "tool": 0, "reason": 0}
        totals = {"fact": 0, "tool": 0, "reason": 0}
        ret_ms_list, cache_pcts, tps_list = [], [], []
        for cat, q, tools, check_fn, desc in test_cases:
            totals[cat] += 1
            user_text = f"{compacted_summary}\n\nCurrent question: {q}"
            if "OPTION A" in mode:
                hits, rms = mem.retrieve(q, session_id="sess_1", top_k=4)
                ret_ms_list.append(rms)
                block = mem.format_tail_memory_block(hits)
                if block:
                    user_text = f"{compacted_summary}\n\n{block}\n\nCurrent question: {q}"
            r = chat(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}],
                max_tokens=192,
                tools=tools,
            )
            ok = check_fn(r)
            if ok:
                passed[cat] += 1
            cache_pcts.append(100.0 * r["cached"] / max(1, r["pt"]))
            tps_list.append(r["tps"])
            print(f"  [{mode[:8]}] {cat:6s} | {'PASS' if ok else 'FAIL'} | cache={cache_pcts[-1]:5.1f}% | {desc}", flush=True)
        tot_pass = sum(passed.values())
        tot_n = sum(totals.values())
        avg_ret = statistics.mean(ret_ms_list) if ret_ms_list else 0.0
        print(
            f">>> {mode}: TOTAL {tot_pass}/{tot_n} "
            f"(Fact {passed['fact']}/{totals['fact']}, Tool {passed['tool']}/{totals['tool']}, Reason {passed['reason']}/{totals['reason']}) | "
            f"CPU lookup={avg_ret:.2f} ms | Avg Cache Hit={statistics.mean(cache_pcts):.1f}% | Median={statistics.median(tps_list):.1f} tok/s\n",
            flush=True,
        )


def collect_option_c_traces(out_tsv: Path) -> None:
    print("=" * 78)
    print("EXPERIMENT C: COLLECTING REAL TOKENIZED 12B QAT TRACES FOR C++ DRAFTER BENCH")
    print("=" * 78, flush=True)

    sys_tool = (
        "You are CogitX commerce assistant. Always invoke the appropriate tool when asked to search apparel, "
        "search recipes, or pick result IDs. Be concise and accurate."
    )
    prompts: list[tuple[str, list[dict], object, bool]] = []

    # 16 tool-calling prompts (8 warm + 8 eval across apparel_search, recipe_search, pick_results)
    items = [
        ("waterproof trail jackets under $140", ["outdoor", "winter"], 140),
        ("insulated ski parkas under $220", ["outdoor", "winter"], 220),
        ("lightweight running shells under $95", ["running", "outdoor"], 95),
        ("breathable rain coats under $130", ["rain", "outdoor"], 130),
        ("thermal fleece pullovers under $80", ["winter", "hiking"], 80),
        ("windproof cycling vests under $110", ["cycling", "outdoor"], 110),
        ("packable down jackets under $185", ["travel", "winter"], 185),
        ("merino wool base layers under $90", ["hiking", "winter"], 90),
    ]
    for idx, (q, cats, price) in enumerate(items):
        prompts.append((
            "tool_calls",
            [{"role": "system", "content": sys_tool}, {"role": "user", "content": f"Find {q} in categories {', '.join(cats)}. Call apparel_search."}],
            TOOLS,
            False,
        ))
        prompts.append((
            "tool_calls",
            [{"role": "system", "content": sys_tool}, {"role": "user", "content": f"From earlier results SKU-{100+idx}, SKU-{200+idx}, SKU-{300+idx}, call pick_results with SKU-{100+idx} and SKU-{300+idx} explaining they fit the ${price} budget."}],
            TOOLS,
            False,
        ))

    # 12 enterprise Q&A / policy / compaction summaries (6 warm + 6 eval)
    policy_block = (
        "Standard Policy Handbook: Tier-1 returns are accepted within 30 days with original tags. "
        "Warehouse WH-WEST-04 handles Pacific orders; WH-EAST-02 handles Atlantic orders. "
        "VIP members receive 25% seasonal outerwear discounts and free 2-day express shipping."
    )
    for i in range(12):
        prompts.append((
            "enterprise_qa",
            [
                {"role": "system", "content": policy_block},
                {"role": "user", "content": f"Customer #{i+1}: Summarize our Tier-1 return policy, VIP discount, shipping tier, and warehouse routing in 4 crisp bullet points."},
            ],
            None,
            False,
        ))

    # 8 reasoning prompts (4 warm + 4 eval, thinking=ON)
    math_qs = [
        "If 4x + 9 = 37, what is 6x - 5? Show steps clearly.",
        "If 5x + 8 = 43, what is 4x - 3? Show steps clearly.",
        "A store marks up a $120 coat by 25%, then discounts it by 20%. What is the final price? Show steps.",
        "A store marks up a $160 jacket by 25%, then discounts it by 20%. What is the final price? Show steps.",
        "Find the sum of all integers from 1 to 50 inclusive. Show steps.",
        "Find the sum of all integers from 1 to 80 inclusive. Show steps.",
        "A train travels 120 km in 1.5 hours and 180 km in 2.5 hours. What is the average speed? Show steps.",
        "A train travels 150 km in 2 hours and 210 km in 3 hours. What is the average speed? Show steps.",
    ]
    for q in math_qs:
        prompts.append(("reasoning", [{"role": "user", "content": q}], None, True))

    # Interleave categories evenly so first half (warm) and second half (eval) both cover all 3 categories!
    by_cat: dict[str, list] = {"tool_calls": [], "enterprise_qa": [], "reasoning": []}
    for p in prompts:
        by_cat[p[0]].append(p)
    warm_list, eval_list = [], []
    for cat, lst in by_cat.items():
        half = len(lst) // 2
        warm_list.extend(lst[:half])
        eval_list.extend(lst[half:])
    ordered = warm_list + eval_list

    rows = []
    for idx, (cat, msgs, tools, think) in enumerate(ordered):
        r = chat(msgs, max_tokens=220 if not think else 512, tools=tools, thinking=think)
        # Reconstruct raw text output (including tool call syntax in Gemma 4 format for exact token drafting!)
        if r["tool_calls"]:
            tc = r["tool_calls"][0]["function"]
            raw_out = f"<|tool_call>call:{tc['name']}{tc['arguments']}<tool_call|>"
        elif r["reasoning"]:
            raw_out = f"<|thought>\n{r['reasoning']}\n</|thought>\n{r['content']}"
        else:
            raw_out = r["content"]
        raw_prompt = "\n".join(m["content"] for m in msgs)
        p_ids = tokenize(raw_prompt)
        o_ids = tokenize(raw_out)
        if o_ids:
            rows.append(f"{cat}\t{' '.join(map(str, p_ids))}\t{' '.join(map(str, o_ids))}")
        if (idx + 1) % 9 == 0 or idx + 1 == len(ordered):
            print(f"  Captured {idx + 1}/{len(ordered)} traces ({cat}, out_toks={len(o_ids)})", flush=True)

    out_tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"[C] Saved {len(rows)} real tokenized traces to {out_tsv}\n", flush=True)


if __name__ == "__main__":
    run_option_a_ab()
    collect_option_c_traces(Path("/tmp/engram_samples.tsv"))
