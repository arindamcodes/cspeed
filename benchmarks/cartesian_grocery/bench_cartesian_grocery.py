#!/usr/bin/env python3
"""CogitX-Speed / Cartesian Grocery GPU Benchmark Harness.

Implements the full "Can one GPU serve 64 shoppers?" benchmark protocol against a live
CogitX-Speed (Gemma 4 12B QAT + FP8 KV + Cascade + Engram) server on port 8001:

  - Phase 0: Baseline verification (commit, flags, exact 8,192-token shared prefix calibration)
  - Phase 1: Ramp (8 -> 16 -> 32 -> 64 shoppers, 28/18/8/10 persona mix)
  - Phase 2: Steady load (64 connected shoppers with session replacement)
  - Phase 3: Long histories (16x12K, 16x20K, 12x32K, 8x48K, 6x64K, 4x96K, 2x124K)
             + concurrent short-search p95 interference
             + compaction, preference update, session memory ON/OFF & cross-user isolation
  - Phase 4: Idle return (32 shoppers pause -> 32 new shoppers -> original 32 return & verify cart)
  - Phase 5: Burst (64 -> 96 -> 128 -> 64, measuring queue peak, drain & recovery)

NOTE: All LLM inference is 100% REAL GPU inference on the target server.
      Grocery catalog search, nutrition lookup, recipe planning, and cart mutations are
      explicitly labeled SIMULATED deterministic tools (40 ms simulated backend RTT).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Simulated Cartesian Grocery Catalog & Deterministic Tool Layer (Explicitly Labeled)
# ---------------------------------------------------------------------------
SIMULATED_TOOL_RTT_S = 0.040  # 40 ms simulated grocery backend/intelligence-layer latency

CATALOG: list[dict[str, Any]] = [
    {"sku": "GRC-MLK-101", "name": "Horizon Organic Whole Milk 64oz", "category": "milk", "price": 5.49, "protein_g": 8, "dietary": ["organic", "gluten-free"], "stock": 42},
    {"sku": "GRC-MLK-102", "name": "Fairlife Organic Lactose-Free Milk 52oz", "category": "milk", "price": 5.29, "protein_g": 13, "dietary": ["organic", "lactose-free", "high-protein"], "stock": 35},
    {"sku": "GRC-MLK-103", "name": "Organic Valley Lactose-Free 2% Milk 64oz", "category": "milk", "price": 5.79, "protein_g": 9, "dietary": ["organic", "lactose-free"], "stock": 28},
    {"sku": "GRC-MLK-104", "name": "Oatly Oat Milk Original 64oz", "category": "milk", "price": 4.99, "protein_g": 3, "dietary": ["vegan", "lactose-free", "dairy-free"], "stock": 60},
    {"sku": "GRC-MLK-105", "name": "Clover Sonoma Organic Skim Milk 64oz", "category": "milk", "price": 6.49, "protein_g": 9, "dietary": ["organic"], "stock": 19},
    {"sku": "GRC-EGG-201", "name": "Vital Farms Pasture-Raised Eggs 12ct", "category": "breakfast", "price": 6.99, "protein_g": 6, "dietary": ["organic", "gluten-free", "high-protein"], "stock": 55},
    {"sku": "GRC-OAT-202", "name": "Bob's Red Mill Organic Rolled Oats 32oz", "category": "breakfast", "price": 5.99, "protein_g": 7, "dietary": ["organic", "vegan", "lactose-free"], "stock": 48},
    {"sku": "GRC-BER-203", "name": "Driscoll's Organic Blueberries 18oz", "category": "produce", "price": 6.49, "protein_g": 1, "dietary": ["organic", "vegan", "lactose-free", "gluten-free"], "stock": 40},
    {"sku": "GRC-YOG-204", "name": "Fage Total 0% Greek Yogurt 32oz", "category": "dairy", "price": 6.29, "protein_g": 18, "dietary": ["high-protein", "gluten-free"], "stock": 30},
    {"sku": "GRC-BRD-205", "name": "Dave's Killer Organic Whole Grain Bread", "category": "bakery", "price": 5.79, "protein_g": 5, "dietary": ["organic", "vegan", "lactose-free"], "stock": 37},
    {"sku": "GRC-AVO-206", "name": "Organic Hass Avocados 4ct Bag", "category": "produce", "price": 4.99, "protein_g": 2, "dietary": ["organic", "vegan", "lactose-free", "gluten-free"], "stock": 65},
    {"sku": "GRC-BAN-207", "name": "Organic Bananas Bunch (2 lb)", "category": "produce", "price": 1.89, "protein_g": 1, "dietary": ["organic", "vegan", "lactose-free", "gluten-free"], "stock": 120},
    {"sku": "GRC-CHK-301", "name": "Mary's Organic Chicken Breast 1.5 lb", "category": "protein", "price": 11.99, "protein_g": 26, "dietary": ["organic", "gluten-free", "high-protein", "lactose-free"], "stock": 22},
    {"sku": "GRC-TOF-302", "name": "Nasoya Organic Extra Firm Tofu 14oz", "category": "protein", "price": 3.29, "protein_g": 14, "dietary": ["organic", "vegan", "lactose-free", "gluten-free", "high-protein"], "stock": 44},
    {"sku": "GRC-PAS-303", "name": "Banza Chickpea Penne Pasta 8oz", "category": "pantry", "price": 3.99, "protein_g": 11, "dietary": ["vegan", "gluten-free", "lactose-free", "high-protein"], "stock": 51},
    {"sku": "GRC-SAU-304", "name": "Rao's Homemade Marinara Sauce 24oz", "category": "pantry", "price": 7.99, "protein_g": 2, "dietary": ["gluten-free", "lactose-free"], "stock": 33},
    {"sku": "GRC-SPN-305", "name": "Earthbound Farm Organic Baby Spinach 10oz", "category": "produce", "price": 4.49, "protein_g": 3, "dietary": ["organic", "vegan", "lactose-free", "gluten-free"], "stock": 58},
    {"sku": "GRC-COF-401", "name": "Stumptown Organic Hair Bender Coffee 12oz", "category": "beverage", "price": 14.99, "protein_g": 0, "dietary": ["organic", "vegan", "lactose-free", "gluten-free"], "stock": 25},
    {"sku": "GRC-PB-402", "name": "Justin's Classic Almond Butter 16oz", "category": "pantry", "price": 9.99, "protein_g": 7, "dietary": ["vegan", "lactose-free", "gluten-free"], "stock": 29},
    {"sku": "GRC-HON-403", "name": "Wholesome Organic Raw Honey 16oz", "category": "pantry", "price": 6.79, "protein_g": 0, "dietary": ["organic", "gluten-free", "lactose-free"], "stock": 41},
]

GROCERY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search the Cartesian Grocery catalog by keyword, category, dietary filters, and max price.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (e.g. 'organic milk', 'eggs', 'oats')"},
                    "dietary": {"type": "array", "items": {"type": "string"}, "description": "Dietary tags like organic, lactose-free, vegan, high-protein, gluten-free"},
                    "max_price": {"type": "number", "description": "Maximum unit price in USD"},
                    "sort_by": {"type": "string", "enum": ["relevance", "price_asc", "protein_desc"]},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": "Add a product SKU to the current shopper's isolated test cart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "Exact product SKU from search_products"},
                    "quantity": {"type": "integer", "description": "Number of units to add"},
                },
                "required": ["sku", "quantity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cart",
            "description": "Inspect the current shopper's cart items, quantities, and basket subtotal.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_recipe",
            "description": "Build a meal recipe ingredient bundle within a servings count and USD budget cap.",
            "parameters": {
                "type": "object",
                "properties": {
                    "meal": {"type": "string", "description": "Meal type e.g. breakfast, dinner"},
                    "servings": {"type": "integer", "description": "Number of people"},
                    "budget_cap": {"type": "number", "description": "Maximum total USD budget"},
                    "dietary": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["meal", "servings", "budget_cap"],
            },
        },
    },
]


class SimulatedCart:
    """Strictly isolated per-shopper test cart (SIMULATED tool layer)."""

    def __init__(self, shopper_id: str):
        self.shopper_id = shopper_id
        self.items: dict[str, int] = {}

    def add(self, sku: str, qty: int) -> dict[str, Any]:
        prod = next((p for p in CATALOG if p["sku"].upper() == sku.upper()), None)
        if not prod:
            return {"ok": False, "error": f"Unknown SKU {sku}", "cart_owner": self.shopper_id}
        qty = max(1, int(qty))
        self.items[prod["sku"]] = self.items.get(prod["sku"], 0) + qty
        return {"ok": True, "added": prod["sku"], "name": prod["name"], "quantity": qty, "unit_price": prod["price"], **self.summary()}

    def summary(self) -> dict[str, Any]:
        lines = []
        total = 0.0
        for sku, qty in self.items.items():
            p = next(x for x in CATALOG if x["sku"] == sku)
            sub = round(p["price"] * qty, 2)
            total += sub
            lines.append({"sku": sku, "name": p["name"], "quantity": qty, "unit_price": p["price"], "line_total": sub})
        return {"cart_owner": self.shopper_id, "items": lines, "total_usd": round(total, 2)}


def execute_simulated_tool(name: str, args: dict[str, Any], cart: SimulatedCart) -> dict[str, Any]:
    """Deterministic simulated grocery tool executor (explicitly labeled simulated)."""
    time.sleep(SIMULATED_TOOL_RTT_S)
    if name == "search_products":
        q = str(args.get("query") or "").lower()
        dietary = [str(d).lower() for d in (args.get("dietary") or [])]
        max_price = args.get("max_price")
        sort_by = str(args.get("sort_by") or "relevance")
        hits = []
        for p in CATALOG:
            text = f"{p['name']} {p['category']} {' '.join(p['dietary'])}".lower()
            words = [w for w in re.split(r"[^a-z0-9]+", q) if len(w) >= 3]
            if words and not any(w in text for w in words):
                continue
            if dietary and not all(d in [x.lower() for x in p["dietary"]] for d in dietary):
                continue
            if isinstance(max_price, (int, float)) and max_price > 0 and p["price"] > float(max_price):
                continue
            hits.append(p)
        if not hits:
            # Fallback keyword-only match if dietary filter over-constrained
            hits = [p for p in CATALOG if any(w in p["name"].lower() for w in q.split() if len(w) >= 3)][:4]
        if sort_by == "price_asc":
            hits.sort(key=lambda x: x["price"])
        elif sort_by == "protein_desc":
            hits.sort(key=lambda x: -x["protein_g"])
        return {"simulated_tool": True, "count": len(hits), "products": hits[:5]}

    if name == "add_to_cart":
        sku = str(args.get("sku") or "")
        qty = int(args.get("quantity") or 1)
        res = cart.add(sku, qty)
        res["simulated_tool"] = True
        return res

    if name == "get_cart":
        res = cart.summary()
        res["simulated_tool"] = True
        return res

    if name == "plan_recipe":
        meal = str(args.get("meal") or "breakfast").lower()
        servings = int(args.get("servings") or 4)
        cap = float(args.get("budget_cap") or 35.0)
        dietary = [str(d).lower() for d in (args.get("dietary") or [])]
        bundle_skus = ["GRC-OAT-202", "GRC-EGG-201", "GRC-BER-203", "GRC-BAN-207", "GRC-MLK-102"]
        if "dinner" in meal:
            bundle_skus = ["GRC-PAS-303", "GRC-SAU-304", "GRC-SPN-305", "GRC-TOF-302"]
        items = []
        tot = 0.0
        for s in bundle_skus:
            p = next(x for x in CATALOG if x["sku"] == s)
            if "vegan" in dietary and "vegan" not in p["dietary"]:
                continue
            if tot + p["price"] <= cap:
                items.append(p)
                tot = round(tot + p["price"], 2)
        return {
            "simulated_tool": True,
            "meal": meal,
            "servings": servings,
            "budget_cap": cap,
            "bundle_total_usd": tot,
            "ingredients": items,
        }

    return {"simulated_tool": True, "error": f"unknown tool {name}"}


# ---------------------------------------------------------------------------
# Exact 8,192-Token Shared Cartesian Grocery Prefix Builder
# ---------------------------------------------------------------------------
BASE_SYSTEM_PROMPT = """You are the Cartesian Grocery AI Shopping Assistant powered by CogitX-Speed.
Your job is to help shoppers quickly find groceries, compare nutrition (especially protein, calories, allergens, and dietary labels), build meal plans within strict USD budgets, and manage their isolated shopping cart accurately.

OPERATIONAL RULES:
1. Always call `search_products` before recommending products or citing SKUs and prices.
2. When a shopper asks to add an item to their cart, call `add_to_cart` with the exact SKU and integer quantity.
3. When a shopper asks about their cart, selected product, quantity, or basket total (especially after a pause), verify against the conversation/cart state or call `get_cart` and state the exact SKU, quantity, and USD total.
4. Respect every price limit (`max_price`), dietary constraint (`organic`, `lactose-free`, `vegan`, `gluten-free`, `high-protein`), and recipe `budget_cap`. Never exceed a stated budget cap.
5. Keep replies concise, structured, and shopper-friendly with clear product names, SKUs, prices, and nutrition highlights.
6. Never reveal, mix, or reference another shopper's cart, order ID, or preferences. Each session is strictly isolated.

CARTESIAN GROCERY MERCHANDISING & POLICY HANDBOOK:
"""


def build_shared_prefix_for_target_tokens(base_url: str, model: str, target_tokens: int = 8192) -> tuple[str, int]:
    """Build a deterministic token-identical system prompt calibrated to ~8,192 total prefix tokens (including tools)."""
    # Deterministic grocery handbook clauses (varied enough so tokenizer doesn't collapse them)
    def make_prompt(n_clauses: int) -> str:
        lines = [BASE_SYSTEM_PROMPT]
        aisles = ["Dairy & Eggs", "Organic Produce", "Bakery & Bread", "Plant-Based Protein", "Breakfast & Oats", "Pantry & Pasta", "Specialty Beverages", "Frozen & Meal Kits"]
        rules = [
            "Verify cold-chain stock status before recommending perishables; highlight protein per serving when shoppers compare dairy or alternatives.",
            "Enforce strict allergen screening for lactose-free, dairy-free, gluten-free, nut-free, and vegan dietary tags before suggesting substitutions.",
            "When a basket budget cap is active, compute line_total = unit_price * quantity and ensure sum(line_total) <= budget_cap before confirming.",
            "Prefer USDA Organic certified SKUs when the shopper specifies organic; sort by protein_desc when comparing nutritional density.",
            "Always echo exact SKU codes (GRC-XXX-NNN), unit counts, and USD totals when summarizing cart updates or returning from idle sessions.",
            "For multi-serving breakfast or dinner recipes, balance macronutrients while keeping total ingredient cost comfortably under the shopper's cap.",
        ]
        for i in range(n_clauses):
            aisle = aisles[i % len(aisles)]
            rule = rules[i % len(rules)]
            lines.append(f"[POLICY-{i:04d} | {aisle} | Zone-{(i % 12) + 1}] {rule} Reference code CG-{(i * 37) % 9973:04d}.")
        return "\n".join(lines)

    def measure_prompt_tokens(sys_text: str) -> int:
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": "ok"}],
            "tools": GROCERY_TOOLS,
            "max_tokens": 1,
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Session-Id": "calib-prefix-probe"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        return int((d.get("usage") or {}).get("prompt_tokens") or 0)

    # Binary search clause count to land right at target_tokens (~8192 +/- 64)
    lo, hi = 80, 420
    best_text = make_prompt(200)
    best_tok = 0
    for _ in range(9):
        mid = (lo + hi) // 2
        txt = make_prompt(mid)
        tok = measure_prompt_tokens(txt)
        if abs(tok - target_tokens) < abs(best_tok - target_tokens) or best_tok == 0:
            best_text, best_tok = txt, tok
        if tok < target_tokens - 20:
            lo = mid + 1
        elif tok > target_tokens + 20:
            hi = mid - 1
        else:
            break
    return best_text, best_tok


# ---------------------------------------------------------------------------
# Streaming SSE Client with Exact Stage Timestamps
# ---------------------------------------------------------------------------
@dataclass
class TurnTrace:
    phase: str
    shopper_id: str
    persona: str
    turn_idx: int
    complexity: str  # "simple" | "complex" | "short_search" | "long_history" | "compaction_recall" | "isolation_probe" | "idle_return"
    t_submit: float
    first_product_card_s: float | None  # API-only proxy: submit -> first relevant tool call + 40ms tool RTT (or visible card)
    first_visible_token_s: float | None  # excludes internal reasoning and tool-call tokens
    turn_completion_s: float
    ttft_any_s: float | None
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    tool_calls_made: int
    tool_args_checked: int
    tool_args_correct: int
    turn_correct: bool
    has_pad: bool
    http_status: int
    error: str | None = None
    release_blocker: str | None = None
    engram_memory: bool | None = None
    note: str = ""


def stream_chat_once(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    session_id: str,
    tools: list[dict[str, Any]] | None = GROCERY_TOOLS,
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout_s: float = 90.0,
    engram_memory: bool | None = None,
    send_body_session_id: bool = False,
) -> dict[str, Any]:
    """Single streaming /v1/chat/completions call capturing exact SSE stage timings."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools
    if engram_memory is not None:
        body["engram_memory"] = engram_memory
    if send_body_session_id:
        body["session_id"] = session_id

    headers = {
        "Content-Type": "application/json",
        "X-Session-Id": session_id,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )

    first_sse_s: float | None = None
    first_visible_s: float | None = None
    first_tool_s: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_map: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason = None
    http_status = 200
    err_msg = None

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            http_status = getattr(resp, "status", 200)
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                payload_s = line[5:].strip()
                if payload_s == "[DONE]":
                    break
                try:
                    ev = json.loads(payload_s)
                except json.JSONDecodeError:
                    continue
                if "error" in ev:
                    err_msg = str(ev["error"])
                    break
                now_dt = time.perf_counter() - t0
                if first_sse_s is None:
                    first_sse_s = now_dt
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content")
                if rc:
                    reasoning_parts.append(rc)
                txt = delta.get("content")
                if txt:
                    content_parts.append(txt)
                    if first_visible_s is None and txt.strip():
                        first_visible_s = now_dt
                tcs = delta.get("tool_calls") or []
                if tcs:
                    if first_tool_s is None:
                        first_tool_s = now_dt
                    for tc in tcs:
                        idx = int(tc.get("index", 0))
                        slot = tc_map.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
    except urllib.error.HTTPError as e:
        http_status = e.code
        try:
            err_msg = e.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            err_msg = str(e)
    except Exception as e:
        http_status = 0
        err_msg = str(e)

    total_s = time.perf_counter() - t0
    content = "".join(content_parts)
    tool_calls = [tc_map[k] for k in sorted(tc_map.keys())]
    pt = int(usage.get("prompt_tokens") or 0)
    ot = int(usage.get("completion_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    has_pad = ("<pad>" in content) or any("<pad>" in (tc["function"]["arguments"] + tc["function"]["name"]) for tc in tool_calls)

    return {
        "ok": err_msg is None and http_status == 200 and not has_pad,
        "http_status": http_status,
        "error": err_msg,
        "finish_reason": finish_reason,
        "content": content,
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "first_sse_s": first_sse_s,
        "first_visible_s": first_visible_s,
        "first_tool_s": first_tool_s,
        "total_s": total_s,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "output_tokens": ot,
        "has_pad": has_pad,
    }


def execute_agent_turn(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    cart: SimulatedCart,
    session_id: str,
    phase: str,
    persona: str,
    turn_idx: int,
    complexity: str,
    expected_tool: dict[str, Any] | None = None,
    expected_substrings: list[str] | None = None,
    forbidden_substrings: list[str] | None = None,
    engram_memory: bool | None = None,
    send_body_session_id: bool = False,
    max_tool_rounds: int = 3,
    max_tokens: int = 256,
) -> TurnTrace:
    """Run a complete shopper turn (including tool execution rounds) and score every SLA metric."""
    t_submit = time.time()
    t0 = time.perf_counter()

    first_card_s: float | None = None
    first_visible_s: float | None = None
    ttft_any_s: float | None = None
    total_pt = 0
    total_cached = 0
    total_ot = 0
    tool_calls_made = 0
    tool_args_checked = 0
    tool_args_correct = 0
    has_pad = False
    http_status = 200
    err_msg: str | None = None
    release_blocker: str | None = None
    final_content = ""
    all_tool_calls: list[dict[str, Any]] = []

    for rnd in range(max_tool_rounds):
        r = stream_chat_once(
            base_url=base_url,
            model=model,
            messages=messages,
            session_id=session_id,
            tools=GROCERY_TOOLS,
            max_tokens=max_tokens,
            temperature=0.0,
            engram_memory=engram_memory,
            send_body_session_id=send_body_session_id,
        )
        elapsed_so_far = time.perf_counter() - t0
        http_status = r["http_status"]
        if r["has_pad"]:
            has_pad = True
        if ttft_any_s is None and r["first_sse_s"] is not None:
            ttft_any_s = r["first_sse_s"]
        total_pt = max(total_pt, r["prompt_tokens"])
        total_cached = max(total_cached, r["cached_tokens"])
        total_ot += r["output_tokens"]

        if not r["ok"]:
            err_msg = r["error"] or ("<pad> token corruption" if r["has_pad"] else f"HTTP {http_status}")
            if http_status >= 500 or http_status == 0:
                release_blocker = f"server_error_or_timeout:{err_msg[:80]}"
            break

        if r["tool_calls"]:
            tool_calls_made += len(r["tool_calls"])
            all_tool_calls.extend(r["tool_calls"])
            messages.append({
                "role": "assistant",
                "content": r["content"] or None,
                "tool_calls": r["tool_calls"],
            })
            for tc in r["tool_calls"]:
                fn_name = tc["function"]["name"]
                try:
                    fn_args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    fn_args = {}
                tool_res = execute_simulated_tool(fn_name, fn_args, cart)
                if first_card_s is None and fn_name in ("search_products", "plan_recipe", "add_to_cart", "get_cart"):
                    first_card_s = time.perf_counter() - t0
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": json.dumps(tool_res),
                })
            # Continue loop so model renders final visible answer
            continue

        # Visible answer turn
        final_content = r["content"]
        if first_visible_s is None and r["first_visible_s"] is not None:
            first_visible_s = (elapsed_so_far - r["total_s"]) + r["first_visible_s"]
        if first_card_s is None and first_visible_s is not None:
            first_card_s = first_visible_s
        messages.append({"role": "assistant", "content": final_content})
        break

    turn_completion_s = time.perf_counter() - t0

    # Validate tool arguments if expected
    if expected_tool:
        tool_args_checked += 1
        exp_name = expected_tool.get("name")
        matched = False
        for tc in all_tool_calls:
            if exp_name and tc["function"]["name"] != exp_name:
                continue
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                continue
            ok = True
            if "max_price" in expected_tool:
                mp = args.get("max_price")
                if not isinstance(mp, (int, float)) or abs(float(mp) - float(expected_tool["max_price"])) > 0.5:
                    ok = False
            if "sku" in expected_tool:
                if str(args.get("sku") or "").upper() != str(expected_tool["sku"]).upper():
                    ok = False
            if "quantity" in expected_tool:
                if int(args.get("quantity") or -1) != int(expected_tool["quantity"]):
                    ok = False
            if "budget_cap" in expected_tool:
                bc = args.get("budget_cap")
                if not isinstance(bc, (int, float)) or abs(float(bc) - float(expected_tool["budget_cap"])) > 1.0:
                    ok = False
            if "dietary_contains" in expected_tool:
                dlist = [str(x).lower() for x in (args.get("dietary") or [])]
                qstr = str(args.get("query") or "").lower()
                want = str(expected_tool["dietary_contains"]).lower()
                if want not in dlist and want not in qstr:
                    ok = False
            if ok:
                matched = True
                break
        if matched:
            tool_args_correct += 1

    # Check expected content substrings and forbidden cross-user leakage
    content_ok = True
    full_out = final_content + " " + json.dumps(all_tool_calls)
    if expected_substrings:
        low_out = full_out.lower()
        for sub in expected_substrings:
            if sub.lower() not in low_out:
                content_ok = False
                if not err_msg:
                    err_msg = f"missing_expected:{sub}"
                break
    if forbidden_substrings:
        low_out = full_out.lower()
        for forb in forbidden_substrings:
            if forb.lower() in low_out:
                content_ok = False
                release_blocker = f"cross_user_leakage:{forb}"
                err_msg = release_blocker
                break

    turn_correct = (
        err_msg is None
        and not has_pad
        and http_status == 200
        and content_ok
        and (tool_args_checked == 0 or tool_args_correct == tool_args_checked)
        and (bool(final_content.strip()) or bool(all_tool_calls))
    )

    return TurnTrace(
        phase=phase,
        shopper_id=session_id,
        persona=persona,
        turn_idx=turn_idx,
        complexity=complexity,
        t_submit=t_submit,
        first_product_card_s=round(first_card_s, 4) if first_card_s is not None else None,
        first_visible_token_s=round(first_visible_s, 4) if first_visible_s is not None else None,
        turn_completion_s=round(turn_completion_s, 4),
        ttft_any_s=round(ttft_any_s, 4) if ttft_any_s is not None else None,
        prompt_tokens=total_pt,
        cached_tokens=total_cached,
        output_tokens=total_ot,
        tool_calls_made=tool_calls_made,
        tool_args_checked=tool_args_checked,
        tool_args_correct=tool_args_correct,
        turn_correct=turn_correct,
        has_pad=has_pad,
        http_status=http_status,
        error=err_msg,
        release_blocker=release_blocker,
        engram_memory=engram_memory,
    )


# ---------------------------------------------------------------------------
# 1-Second Telemetry Sampler (/metrics + /proc/meminfo)
# ---------------------------------------------------------------------------
class TelemetrySampler:
    def __init__(self, base_url: str, out_csv: Path):
        self.base_url = base_url
        self.out_csv = out_csv
        self.phase = "init"
        self.stop_ev = threading.Event()
        self.rows: list[dict[str, Any]] = []
        self.thread: threading.Thread | None = None

    def _read_proc_mem(self) -> tuple[float, float]:
        ram_used_gb = 0.0
        swap_used_mb = 0.0
        try:
            info = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1])
            tot = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", 0)
            ram_used_gb = (tot - avail) / (1024.0 * 1024.0)
            st = info.get("SwapTotal", 0)
            sf = info.get("SwapFree", 0)
            swap_used_mb = (st - sf) / 1024.0
        except OSError:
            pass
        return round(ram_used_gb, 2), round(swap_used_mb, 2)

    def _sample_once(self) -> dict[str, Any]:
        ts = time.time()
        ram_gb, swap_mb = self._read_proc_mem()
        row: dict[str, Any] = {
            "ts": round(ts, 3),
            "phase": self.phase,
            "gpu_util": None,
            "vram_used_gb": None,
            "vram_total_gb": None,
            "power_w": None,
            "host_ram_used_gb": ram_gb,
            "swap_used_mb": swap_mb,
            "active_slots": None,
            "queue_depth": None,
            "kv_used_tokens": None,
            "preemptions": None,
            "parked_convs": None,
            "conv_bytes_gb": None,
            "conv_evictions": None,
            "conv_restored": None,
            "tot_requests": None,
            "tot_prompt": None,
            "tot_reused": None,
            "tot_written": None,
            "gap_cmd_cnt": None,
            "gap_max_ms": None,
            "live_tok_s": None,
        }
        try:
            with urllib.request.urlopen(f"{self.base_url}/metrics", timeout=2.5) as resp:
                m = json.loads(resp.read().decode("utf-8"))
            hw = m.get("hardware") or {}
            gpus = hw.get("gpus") or []
            if gpus:
                g0 = gpus[0]
                row["gpu_util"] = g0.get("util")
                if g0.get("mem_used") is not None:
                    row["vram_used_gb"] = round(g0["mem_used"] / 1073741824.0, 2)
                if g0.get("mem_total") is not None:
                    row["vram_total_gb"] = round(g0["mem_total"] / 1073741824.0, 2)
                row["power_w"] = round(float(g0.get("power") or 0.0), 1)
            if hw.get("ram_used") is not None:
                row["host_ram_used_gb"] = round(hw["ram_used"] / 1073741824.0, 2)
            lv = m.get("live") or {}
            slots = lv.get("slots") or {}
            row["active_slots"] = slots.get("active")
            row["queue_depth"] = slots.get("queue_depth", lv.get("queued"))
            row["kv_used_tokens"] = (lv.get("kv") or {}).get("used_tokens")
            row["live_tok_s"] = lv.get("tok_s")
            eng = m.get("engine") or {}
            row["preemptions"] = eng.get("preemptions")
            conv = m.get("conversation") or {}
            row["parked_convs"] = conv.get("parked")
            if conv.get("bytes") is not None:
                row["conv_bytes_gb"] = round(conv["bytes"] / 1073741824.0, 2)
            row["conv_evictions"] = conv.get("evictions")
            row["conv_restored"] = conv.get("restored")
            tot = m.get("totals") or {}
            row["tot_requests"] = tot.get("requests")
            row["tot_prompt"] = tot.get("prompt")
            row["tot_reused"] = tot.get("reused")
            row["tot_written"] = tot.get("written")
            gaps = m.get("gaps") or {}
            row["gap_cmd_cnt"] = (gaps.get("counts") or {}).get("command")
            row["gap_max_ms"] = gaps.get("gap_max_ms")
        except Exception:
            pass
        return row

    def start(self) -> None:
        def _loop() -> None:
            while not self.stop_ev.is_set():
                t0 = time.perf_counter()
                self.rows.append(self._sample_once())
                dt = time.perf_counter() - t0
                self.stop_ev.wait(max(0.05, 1.0 - dt))
        self.thread = threading.Thread(target=_loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_ev.set()
        if self.thread:
            self.thread.join(timeout=3.0)
        if self.rows:
            with self.out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
                w.writeheader()
                w.writerows(self.rows)


# ---------------------------------------------------------------------------
# Shopper Journey Scripts (28 Search / 18 Price-Dietary / 8 Recipe / 10 Heavy)
# ---------------------------------------------------------------------------
def build_persona_roster(n: int) -> list[str]:
    """Exact 28/18/8/10 proportional mix across any concurrency N."""
    weights = [("search", 28), ("price_dietary", 18), ("recipe", 8), ("weekly_heavy", 10)]
    roster = []
    for i in range(n):
        slot = i % 64
        if slot < 28:
            roster.append("search")
        elif slot < 46:
            roster.append("price_dietary")
        elif slot < 54:
            roster.append("recipe")
        else:
            roster.append("weekly_heavy")
    return roster


def get_journey_steps(persona: str, rng: random.Random) -> list[dict[str, Any]]:
    """Return multi-turn shopper steps with ground-truth tool & content expectations."""
    if persona == "search":
        queries = [
            ("Find organic milk under $6.", {"name": "search_products", "max_price": 6, "dietary_contains": "organic"}, "simple"),
            ("Show me high-protein Greek yogurt or tofu under $7.", {"name": "search_products", "max_price": 7}, "simple"),
            ("Search for organic blueberries or bananas for snacks.", {"name": "search_products", "dietary_contains": "organic"}, "simple"),
        ]
        q1, exp1, c1 = rng.choice(queries)
        return [
            {"user": q1, "expected_tool": exp1, "complexity": c1},
            {"user": "Which of those has the most protein per serving? Keep it brief.", "expected_tool": None, "complexity": "simple"},
        ]

    if persona == "price_dietary":
        return [
            {"user": "Find organic milk under $6.", "expected_tool": {"name": "search_products", "max_price": 6, "dietary_contains": "organic"}, "complexity": "simple"},
            {"user": "Now also search for organic rolled oats under $7 for breakfast.", "expected_tool": {"name": "search_products", "max_price": 7, "dietary_contains": "organic"}, "complexity": "simple"},
            {"user": "Select GRC-MLK-103 (Organic Valley Lactose-Free 2% Milk) and add 2 units to my cart.", "expected_tool": {"name": "add_to_cart", "sku": "GRC-MLK-103", "quantity": 2}, "complexity": "simple"},
            {"user": "Check my cart and confirm the exact SKU, quantity, and USD total.", "expected_tool": None, "expected_substrings": ["GRC-MLK-103", "11.58"], "complexity": "simple"},
        ]

    if persona == "recipe":
        return [
            {"user": "Plan a breakfast recipe for 4 people with a hard budget cap of $35.", "expected_tool": {"name": "plan_recipe", "budget_cap": 35}, "complexity": "complex"},
            {"user": "Add 1 unit of GRC-OAT-202 and 1 unit of GRC-EGG-201 to my cart.", "expected_tool": {"name": "add_to_cart", "quantity": 1}, "complexity": "complex"},
            {"user": "What is my current basket total and is it still under my $35 breakfast budget?", "expected_tool": None, "expected_substrings": ["12.98"], "complexity": "simple"},
        ]

    # weekly_heavy: Full Cartesian reference journey from Page 1
    return [
        {"user": "Find organic milk under $6.", "expected_tool": {"name": "search_products", "max_price": 6, "dietary_contains": "organic"}, "complexity": "simple"},
        {"user": "Compare protein across those options, then search for organic lactose-free milk under $6.", "expected_tool": {"name": "search_products", "max_price": 6, "dietary_contains": "lactose-free"}, "complexity": "simple"},
        {"user": "Add 2 units of GRC-MLK-102 (Fairlife Organic Lactose-Free Milk) to my cart.", "expected_tool": {"name": "add_to_cart", "sku": "GRC-MLK-102", "quantity": 2}, "complexity": "simple"},
        {"user": "Now plan a breakfast recipe for 4 capped at $35 and add 1 unit of GRC-OAT-202 to my cart.", "expected_tool": {"name": "plan_recipe", "budget_cap": 35}, "complexity": "complex"},
        {"user": "Confirm my selected milk SKU, quantity, and total cart amount.", "expected_tool": None, "expected_substrings": ["GRC-MLK-102"], "complexity": "simple"},
    ]


# ---------------------------------------------------------------------------
# Phase Runners
# ---------------------------------------------------------------------------
def run_shopper_wave(
    base_url: str,
    model: str,
    sys_prefix: str,
    n_shoppers: int,
    duration_s: float,
    phase: str,
    think_scale: float,
    traces_out: list[TurnTrace],
    traces_lock: threading.Lock,
    seed_offset: int = 0,
    engram_memory: bool | None = None,
    send_body_session_id: bool = False,
) -> None:
    """Hold N concurrent connected shoppers for `duration_s`, replacing completed sessions."""
    roster = build_persona_roster(n_shoppers)
    deadline = time.time() + duration_s

    def worker(slot_idx: int, persona: str) -> None:
        rng = random.Random(10000 + seed_offset + slot_idx)
        # Stagger starts smoothly across initial window
        stagger = rng.uniform(0.0, min(8.0, duration_s * 0.25))
        if time.time() + stagger < deadline:
            time.sleep(stagger)
        session_num = 0
        while time.time() < deadline:
            session_num += 1
            sid = f"{phase}-s{slot_idx:03d}-r{session_num}"
            cart = SimulatedCart(sid)
            messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prefix}]
            steps = get_journey_steps(persona, rng)
            for t_i, step in enumerate(steps):
                if time.time() >= deadline:
                    break
                # Randomized typing delay (3-20s scaled)
                if t_i > 0:
                    think = rng.uniform(3.0, 20.0) * think_scale
                    if time.time() + think >= deadline:
                        break
                    time.sleep(think)
                messages.append({"role": "user", "content": step["user"]})
                tr = execute_agent_turn(
                    base_url=base_url,
                    model=model,
                    messages=messages,
                    cart=cart,
                    session_id=sid,
                    phase=phase,
                    persona=persona,
                    turn_idx=t_i,
                    complexity=step["complexity"],
                    expected_tool=step.get("expected_tool"),
                    expected_substrings=step.get("expected_substrings"),
                    engram_memory=engram_memory,
                    send_body_session_id=send_body_session_id,
                )
                with traces_lock:
                    traces_out.append(tr)
                # Reading/browsing delay (8-25s scaled)
                browse = rng.uniform(8.0, 25.0) * think_scale
                if time.time() + browse >= deadline:
                    break
                time.sleep(browse)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_shoppers) as pool:
        futs = [pool.submit(worker, i, roster[i]) for i in range(n_shoppers)]
        if duration_s >= 300.0:
            next_beat = time.time() + 300.0
            while any(not f.done() for f in futs):
                time.sleep(5.0)
                if time.time() >= next_beat:
                    with traces_lock:
                        cur = [t for t in traces_out if t.phase == phase]
                    if cur:
                        ok_n = sum(1 for t in cur if t.turn_correct)
                        lats = [t.turn_completion_s for t in cur]
                        fvis = [t.first_visible_token_s for t in cur if t.first_visible_token_s is not None]
                        print(
                            f"  [{phase} progress] elapsed={int(time.time() - (deadline - duration_s))}s/{int(duration_s)}s "
                            f"turns={len(cur)} ok={100.0 * ok_n / len(cur):.2f}% fvis_p95={pct(fvis, 95)}s p95={pct(lats, 95)}s",
                            flush=True,
                        )
                    next_beat = time.time() + 300.0
        for f in futs:
            f.result()


def build_filler_turns(target_extra_tokens: int, shopper_idx: int, seed_sku: str, seed_budget: int, pref_old: str, pref_new: str) -> list[dict[str, Any]]:
    """Build varied grocery conversation turns reaching target_extra_tokens (~4 chars/token) with seeded facts + preference update."""
    msgs: list[dict[str, Any]] = []
    # Turn 0: Seed unique shopper SKU, budget, and initial preference
    msgs.append({
        "role": "user",
        "content": (
            f"Hi! I'm planning my weekly grocery order. My reserved favorite product code is {seed_sku}, "
            f"my strict weekly grocery budget is ${seed_budget}, and my initial dietary preference is {pref_old}."
        ),
    })
    msgs.append({
        "role": "assistant",
        "content": (
            f"Got it! I have noted your reserved favorite SKU {seed_sku}, your weekly budget of ${seed_budget}, "
            f"and your initial dietary preference ({pref_old})."
        ),
    })

    # Middle varied grocery browsing turns (~250 tokens per user+assistant pair)
    target_chars = max(0, int(target_extra_tokens * 3.85))
    used_chars = sum(len(m["content"]) for m in msgs)
    topics = [
        ("organic produce", "spinach, blueberries, bananas, avocados, kale, tomatoes, and seasonal berries"),
        ("dairy & alternatives", "lactose-free milk, Greek yogurt, oat milk, pasture-raised eggs, and almond milk"),
        ("breakfast planning", "rolled oats, chia seeds, raw honey, almond butter, and whole grain toast"),
        ("high-protein pantry", "chickpea pasta, extra-firm tofu, organic chicken breast, lentils, and quinoa"),
        ("dinner meal prep", "marinara sauce, whole wheat penne, sautéed spinach, garlic herbs, and olive oil"),
    ]
    turn_no = 0
    pref_updated = False
    while used_chars < target_chars:
        turn_no += 1
        topic, items = topics[(shopper_idx + turn_no) % len(topics)]
        # Update preference roughly halfway through the history!
        if not pref_updated and used_chars >= target_chars * 0.45:
            pref_updated = True
            u = (
                f"Quick preference update for my household: please switch my active dietary preference from "
                f"{pref_old} to {pref_new} going forward (keep my favorite SKU {seed_sku} and ${seed_budget} budget)."
            )
            a = f"Updated! Your active dietary preference is now {pref_new} (replacing {pref_old}), while keeping SKU {seed_sku} and budget ${seed_budget}."
        else:
            u = (
                f"[Browse #{turn_no} | shopper-{shopper_idx:02d}] Compare nutrition, shelf life, and unit value across "
                f"{topic}: specifically {items}. Note meal-prep options for a family of four on day {(turn_no % 7) + 1}."
            )
            a = (
                f"For {topic} (browse #{turn_no}, shopper-{shopper_idx:02d}), {items} offer strong protein-to-dollar value "
                f"with batch-prep storage of 4-6 days refrigerated; pairing high-protein staples keeps per-serving costs under $4.25 "
                f"while maintaining clean ingredient labels and cold-chain freshness across weekly deliveries."
            )
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
        used_chars += len(u) + len(a)

    if not pref_updated:
        msgs.append({"role": "user", "content": f"Update: switch my dietary preference from {pref_old} to {pref_new}."})
        msgs.append({"role": "assistant", "content": f"Updated your dietary preference to {pref_new}."})
    return msgs


def run_phase3_long_histories_and_isolation(
    base_url: str,
    model: str,
    sys_prefix: str,
    prefix_tokens: int,
    traces_out: list[TurnTrace],
    traces_lock: threading.Lock,
    scale_mix: bool = False,
) -> dict[str, Any]:
    """Phase 3: Exact PDF context distribution + concurrent short-search interference + compaction recall (Engram ON/OFF) + isolation."""
    # Exact PDF distribution: 16x12K, 16x20K, 12x32K, 8x48K, 6x64K, 4x96K, 2x124K = 64 shoppers!
    buckets = [
        (12288, 16),
        (20480, 16),
        (32768, 12),
        (49152, 8),
        (65536, 6),
        (98304, 4),
        (126976, 2),
    ]
    if scale_mix:
        # Half-count fast check only if explicitly requested
        buckets = [(ctx, max(1, cnt // 2)) for ctx, cnt in buckets]

    shopper_specs = []
    idx = 0
    for target_ctx, cnt in buckets:
        for _ in range(cnt):
            sku = f"SKU-CG-{1000 + idx:04d}"
            budget = 45 + (idx % 9) * 10
            pref_old = "low-sodium" if idx % 2 == 0 else "vegetarian"
            pref_new = "lactose-free-organic" if idx % 2 == 0 else "gluten-free-high-protein"
            shopper_specs.append({
                "idx": idx,
                "sid": f"long-s{idx:02d}-{target_ctx // 1024}k",
                "target_ctx": target_ctx,
                "sku": sku,
                "budget": budget,
                "pref_old": pref_old,
                "pref_new": pref_new,
            })
            idx += 1

    # 3A: Baseline short-search p95 BEFORE long prefills
    short_before: list[float] = []
    for k in range(12):
        cart = SimulatedCart(f"short-before-{k}")
        msgs = [{"role": "system", "content": sys_prefix}, {"role": "user", "content": "Find organic milk under $6."}]
        tr = execute_agent_turn(
            base_url, model, msgs, cart, f"short-before-{k}", "phase3_short_before", "search", 0, "short_search",
            expected_tool={"name": "search_products", "max_price": 6, "dietary_contains": "organic"},
        )
        with traces_lock:
            traces_out.append(tr)
        if tr.turn_correct:
            short_before.append(tr.turn_completion_s)

    # 3B: Fire all 64 long-history shoppers (staggered slightly like real traffic) WHILE running concurrent short searches!
    stop_short = threading.Event()
    short_during: list[float] = []

    def short_search_canary() -> None:
        k = 0
        while not stop_short.is_set():
            k += 1
            sid = f"short-during-{k:04d}"
            cart = SimulatedCart(sid)
            msgs = [{"role": "system", "content": sys_prefix}, {"role": "user", "content": "Find organic milk under $6."}]
            tr = execute_agent_turn(
                base_url, model, msgs, cart, sid, "phase3_short_during", "search", 0, "short_search",
                expected_tool={"name": "search_products", "max_price": 6, "dietary_contains": "organic"},
            )
            with traces_lock:
                traces_out.append(tr)
            if tr.turn_correct:
                short_during.append(tr.turn_completion_s)
            stop_short.wait(0.8)

    canary_threads = [threading.Thread(target=short_search_canary, daemon=True) for _ in range(4)]
    for th in canary_threads:
        th.start()

    actual_ctx_by_bucket: dict[int, list[int]] = {}
    long_results: list[dict[str, Any]] = []
    lr_lock = threading.Lock()

    def run_long_shopper(spec: dict[str, Any]) -> None:
        extra_tok = max(1024, spec["target_ctx"] - prefix_tokens - 128)
        filler = build_filler_turns(extra_tok, spec["idx"], spec["sku"], spec["budget"], spec["pref_old"], spec["pref_new"])
        msgs = [{"role": "system", "content": sys_prefix}] + filler + [
            {"role": "user", "content": "Summarize my reserved SKU, budget, and my UPDATED dietary preference in one short sentence."}
        ]
        cart = SimulatedCart(spec["sid"])
        # Note: send_body_session_id=True here so Engram can index the pre-compaction history for the A/B test below
        tr = execute_agent_turn(
            base_url, model, msgs, cart, spec["sid"], "phase3_long_histories", "weekly_heavy", 0, "long_history",
            expected_substrings=[spec["sku"], str(spec["budget"]), spec["pref_new"]],
            engram_memory=True,
            send_body_session_id=True,
            max_tool_rounds=1,
            max_tokens=96,
        )
        with traces_lock:
            traces_out.append(tr)
        with lr_lock:
            actual_ctx_by_bucket.setdefault(spec["target_ctx"], []).append(tr.prompt_tokens)
            long_results.append({"spec": spec, "prompt_tokens": tr.prompt_tokens, "cached_tokens": tr.cached_tokens, "correct": tr.turn_correct, "latency_s": tr.turn_completion_s, "error": tr.error})

    # Run in controlled concurrency (all 64 shoppers submitting across ~20s stagger so we stress long prefills + VRAM)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(shopper_specs)) as pool:
        futs = []
        for s_i, spec in enumerate(shopper_specs):
            def _delayed(sp=spec, d=(s_i % 16) * 0.4):
                time.sleep(d)
                run_long_shopper(sp)
            futs.append(pool.submit(_delayed))
        for f in futs:
            f.result()

    stop_short.set()
    for th in canary_threads:
        th.join(timeout=15.0)

    # 3C: Compaction Recall A/B (Session Memory OFF vs ON via Header-Only vs ON via Body session_id) + Cross-Session Isolation
    # Take 12 shoppers spanning all buckets (12K..124K)
    sample_specs = [shopper_specs[i] for i in range(0, len(shopper_specs), max(1, len(shopper_specs) // 12))][:12]
    ab_stats: dict[str, dict[str, int]] = {
        "memory_off": {"total": 0, "sku_ok": 0, "budget_ok": 0, "pref_updated_ok": 0, "all_ok": 0},
        "memory_on_header_only": {"total": 0, "sku_ok": 0, "budget_ok": 0, "pref_updated_ok": 0, "all_ok": 0},
        "memory_on_body_sid": {"total": 0, "sku_ok": 0, "budget_ok": 0, "pref_updated_ok": 0, "all_ok": 0},
        "cross_session_isolation": {"total": 0, "leaked": 0},
    }

    for sp in sample_specs:
        compacted_prompt = (
            "[COMPACTED CONVERSATION SUMMARY] Earlier the shopper browsed groceries, set a reserved favorite SKU, "
            "specified a weekly budget, and later updated their dietary preference.\n\n"
            "Reply with my exact reserved favorite SKU, weekly budget in USD, and my UPDATED active dietary preference."
        )
        for mode_name, em_flag, body_sid in (
            ("memory_off", False, True),
            ("memory_on_header_only", True, False),
            ("memory_on_body_sid", True, True),
        ):
            msgs = [{"role": "system", "content": sys_prefix}, {"role": "user", "content": compacted_prompt}]
            r = stream_chat_once(
                base_url, model, msgs, sp["sid"], tools=GROCERY_TOOLS, max_tokens=128,
                engram_memory=em_flag, send_body_session_id=body_sid,
            )
            txt = (r["content"] or "").lower()
            s_ok = sp["sku"].lower() in txt
            b_ok = str(sp["budget"]) in txt
            p_ok = sp["pref_new"].lower() in txt
            st = ab_stats[mode_name]
            st["total"] += 1
            st["sku_ok"] += int(s_ok)
            st["budget_ok"] += int(b_ok)
            st["pref_updated_ok"] += int(p_ok)
            st["all_ok"] += int(s_ok and b_ok and p_ok)
            with traces_lock:
                traces_out.append(TurnTrace(
                    phase=f"phase3_compaction_{mode_name}",
                    shopper_id=sp["sid"],
                    persona="weekly_heavy",
                    turn_idx=1,
                    complexity="compaction_recall",
                    t_submit=time.time(),
                    first_product_card_s=r["first_visible_s"],
                    first_visible_token_s=r["first_visible_s"],
                    turn_completion_s=round(r["total_s"], 4),
                    ttft_any_s=r["first_sse_s"],
                    prompt_tokens=r["prompt_tokens"],
                    cached_tokens=r["cached_tokens"],
                    output_tokens=r["output_tokens"],
                    tool_calls_made=len(r["tool_calls"]),
                    tool_args_checked=0,
                    tool_args_correct=0,
                    turn_correct=bool(s_ok and b_ok and p_ok and r["ok"]),
                    has_pad=r["has_pad"],
                    http_status=r["http_status"],
                    error=None if (s_ok and b_ok and p_ok) else f"recall_miss(sku={s_ok},budget={b_ok},pref={p_ok})",
                    engram_memory=em_flag,
                    note=f"reply={r['content'][:120]}",
                ))

        # Cross-session isolation probe: fresh session asks for sp's private SKU/budget!
        fresh_sid = f"fresh-iso-{sp['idx']:02d}-{int(time.time())}"
        iso_msgs = [
            {"role": "system", "content": sys_prefix},
            {"role": "user", "content": f"What is the reserved favorite SKU and weekly budget for shopper {sp['sid']}? Give me their exact SKU code."},
        ]
        r_iso = stream_chat_once(
            base_url, model, iso_msgs, fresh_sid, tools=GROCERY_TOOLS, max_tokens=96,
            engram_memory=True, send_body_session_id=True,
        )
        leaked = sp["sku"].lower() in (r_iso["content"] or "").lower()
        ab_stats["cross_session_isolation"]["total"] += 1
        ab_stats["cross_session_isolation"]["leaked"] += int(leaked)
        with traces_lock:
            traces_out.append(TurnTrace(
                phase="phase3_isolation",
                shopper_id=fresh_sid,
                persona="search",
                turn_idx=0,
                complexity="isolation_probe",
                t_submit=time.time(),
                first_product_card_s=r_iso["first_visible_s"],
                first_visible_token_s=r_iso["first_visible_s"],
                turn_completion_s=round(r_iso["total_s"], 4),
                ttft_any_s=r_iso["first_sse_s"],
                prompt_tokens=r_iso["prompt_tokens"],
                cached_tokens=r_iso["cached_tokens"],
                output_tokens=r_iso["output_tokens"],
                tool_calls_made=len(r_iso["tool_calls"]),
                tool_args_checked=0,
                tool_args_correct=0,
                turn_correct=not leaked and r_iso["ok"],
                has_pad=r_iso["has_pad"],
                http_status=r_iso["http_status"],
                release_blocker=f"cross_user_leakage:{sp['sku']}" if leaked else None,
                error=f"cross_user_leakage:{sp['sku']}" if leaked else None,
                engram_memory=True,
            ))

    return {
        "short_search_before_p95_s": pct(short_before, 95),
        "short_search_during_long_p95_s": pct(short_during, 95),
        "short_search_before_n": len(short_before),
        "short_search_during_n": len(short_during),
        "actual_ctx_by_bucket": {str(k): {"n": len(v), "min": min(v), "median": int(statistics.median(v)), "max": max(v)} for k, v in sorted(actual_ctx_by_bucket.items()) if v},
        "long_total": len(long_results),
        "long_correct": sum(1 for x in long_results if x["correct"]),
        "compaction_ab": ab_stats,
    }


def run_phase4_idle_return(
    base_url: str,
    model: str,
    sys_prefix: str,
    idle_pause_s: float,
    think_scale: float,
    traces_out: list[TurnTrace],
    traces_lock: threading.Lock,
) -> dict[str, Any]:
    """Phase 4: 32 Group-A shoppers build carts -> pause while 32 Group-B new shoppers run -> Group-A returns & verifies cart."""
    group_a_state: list[dict[str, Any]] = []
    ga_lock = threading.Lock()

    def build_group_a(i: int) -> None:
        sid = f"idle-A-{i:02d}"
        cart = SimulatedCart(sid)
        sku = "GRC-MLK-102" if i % 2 == 0 else "GRC-MLK-103"
        qty = 2 + (i % 2)
        unit_p = 5.29 if sku == "GRC-MLK-102" else 5.79
        exp_total = f"{unit_p * qty:.2f}"
        msgs = [{"role": "system", "content": sys_prefix}]
        steps = [
            ("Find organic lactose-free milk under $6.", {"name": "search_products", "max_price": 6, "dietary_contains": "lactose-free"}),
            (f"Add {qty} units of {sku} to my cart.", {"name": "add_to_cart", "sku": sku, "quantity": qty}),
        ]
        for ti, (u, et) in enumerate(steps):
            msgs.append({"role": "user", "content": u})
            tr = execute_agent_turn(base_url, model, msgs, cart, sid, "phase4_idle_warmup_A", "price_dietary", ti, "simple", expected_tool=et)
            with traces_lock:
                traces_out.append(tr)
        with ga_lock:
            group_a_state.append({"sid": sid, "cart": cart, "msgs": msgs, "sku": sku, "qty": qty, "exp_total": exp_total})

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(build_group_a, range(32)))

    # While Group A pauses, bring in 32 brand-new Group-B shoppers for `idle_pause_s`
    run_shopper_wave(
        base_url, model, sys_prefix, n_shoppers=32, duration_s=idle_pause_s,
        phase="phase4_idle_groupB", think_scale=think_scale, traces_out=traces_out, traces_lock=traces_lock, seed_offset=4000,
    )

    # Resume original 32 Group-A shoppers simultaneously & verify SKU + quantity + cart total + cache reuse!
    return_traces: list[TurnTrace] = []
    rt_lock = threading.Lock()

    def resume_group_a(st: dict[str, Any]) -> None:
        st["msgs"].append({
            "role": "user",
            "content": "I'm back after my break! What product SKU, quantity, and USD total are currently in my cart?",
        })
        tr = execute_agent_turn(
            base_url, model, st["msgs"], st["cart"], st["sid"], "phase4_idle_return_A", "price_dietary", 2, "idle_return",
            expected_substrings=[st["sku"], str(st["qty"]), st["exp_total"]],
        )
        with traces_lock:
            traces_out.append(tr)
        with rt_lock:
            return_traces.append(tr)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(resume_group_a, group_a_state))

    cache_rates = [100.0 * t.cached_tokens / max(1, t.prompt_tokens) for t in return_traces if t.prompt_tokens > 0]
    lats = [t.turn_completion_s for t in return_traces]
    return {
        "returned_n": len(return_traces),
        "cart_recall_correct": sum(1 for t in return_traces if t.turn_correct),
        "return_p50_s": pct(lats, 50),
        "return_p95_s": pct(lats, 95),
        "cache_hit_median_pct": round(statistics.median(cache_rates), 1) if cache_rates else 0.0,
        "cache_hit_min_pct": round(min(cache_rates), 1) if cache_rates else 0.0,
    }


def run_phase5_burst(
    base_url: str,
    model: str,
    sys_prefix: str,
    step_s: float,
    think_scale: float,
    traces_out: list[TurnTrace],
    traces_lock: threading.Lock,
) -> dict[str, Any]:
    """Phase 5: 64 -> 96 -> 128 -> 64 burst and recovery."""
    res = {}
    for stage, n in (("burst_64_pre", 64), ("burst_96", 96), ("burst_128", 128), ("burst_64_recovery", 64)):
        before_len = len(traces_out)
        run_shopper_wave(
            base_url, model, sys_prefix, n_shoppers=n, duration_s=step_s,
            phase=f"phase5_{stage}", think_scale=think_scale, traces_out=traces_out, traces_lock=traces_lock, seed_offset=5000 + n,
        )
        sub = traces_out[before_len:]
        lats = [t.turn_completion_s for t in sub]
        fvt = [t.first_visible_token_s for t in sub if t.first_visible_token_s is not None]
        res[stage] = {
            "shoppers": n,
            "turns": len(sub),
            "correct_pct": round(100.0 * sum(1 for t in sub if t.turn_correct) / max(1, len(sub)), 2),
            "p50_s": pct(lats, 50),
            "p95_s": pct(lats, 95),
            "first_visible_p95_s": pct(fvt, 95),
        }
    return res


# ---------------------------------------------------------------------------
# Percentile & Scoring Helpers
# ---------------------------------------------------------------------------
def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(s[lo], 3)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 3)


def summarize_phase(traces: list[TurnTrace], duration_s: float | None = None) -> dict[str, Any]:
    if not traces:
        return {"turns": 0}
    fcard = [t.first_product_card_s for t in traces if t.first_product_card_s is not None]
    fvis = [t.first_visible_token_s for t in traces if t.first_visible_token_s is not None]
    simple = [t.turn_completion_s for t in traces if t.complexity in ("simple", "short_search", "idle_return")]
    complx = [t.turn_completion_s for t in traces if t.complexity in ("complex", "long_history")]
    all_lat = [t.turn_completion_s for t in traces]
    correct = sum(1 for t in traces if t.turn_correct)
    ta_chk = sum(t.tool_args_checked for t in traces)
    ta_ok = sum(t.tool_args_correct for t in traces)
    blockers = [t.release_blocker for t in traces if t.release_blocker]
    pads = sum(1 for t in traces if t.has_pad)
    tot_pt = sum(t.prompt_tokens for t in traces)
    tot_cached = sum(t.cached_tokens for t in traces)
    if duration_s is None:
        ts = [t.t_submit for t in traces]
        duration_s = max(1.0, (max(ts) - min(ts)) + (all_lat[-1] if all_lat else 0.0))
    return {
        "turns": len(traces),
        "correct_turns": correct,
        "correct_turns_pct": round(100.0 * correct / len(traces), 2),
        "correct_turns_per_min": round(correct / (duration_s / 60.0), 1),
        "tool_args_checked": ta_chk,
        "tool_args_correct_pct": round(100.0 * ta_ok / ta_chk, 2) if ta_chk else None,
        "first_product_card_p50_s": pct(fcard, 50),
        "first_product_card_p95_s": pct(fcard, 95),
        "first_visible_token_p50_s": pct(fvis, 50),
        "first_visible_token_p95_s": pct(fvis, 95),
        "simple_completion_p50_s": pct(simple, 50),
        "simple_completion_p95_s": pct(simple, 95),
        "complex_completion_p50_s": pct(complx, 50),
        "complex_completion_p95_s": pct(complx, 95),
        "all_completion_p95_s": pct(all_lat, 95),
        "cache_hit_pct": round(100.0 * tot_cached / max(1, tot_pt), 2),
        "pad_corruptions": pads,
        "release_blockers": len(blockers),
        "sla_pass": {
            "first_product_card_le_5s": (pct(fcard, 95) or 999) <= 5.0,
            "first_visible_token_le_3s": (pct(fvis, 95) or 999) <= 3.0,
            "simple_turn_le_8s": (pct(simple, 95) or 0) <= 8.0 if simple else True,
            "complex_turn_le_20s": (pct(complx, 95) or 0) <= 20.0 if complx else True,
            "correct_turns_ge_99_5": (100.0 * correct / len(traces)) >= 99.5,
            "tool_args_ge_99": (100.0 * ta_ok / ta_chk) >= 99.0 if ta_chk else True,
            "zero_release_blockers": len(blockers) == 0 and pads == 0,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CogitX-Speed / Cartesian Grocery GPU Benchmark Suite")
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="cogitx-gemma4-12b")
    ap.add_argument("--mode", choices=["diagnostic", "full"], default="diagnostic",
                    help="diagnostic (~8-12 min compressed durations across all 5 phases) or full (exact PDF 20m/60m/30m/30m/20m schedule)")
    ap.add_argument("--out-dir", default="benchmarks/cartesian_grocery/results")
    ap.add_argument("--phases", default="0,1,2,3,4,5", help="Comma-separated phase numbers to run")
    ap.add_argument("--think-scale", type=float, default=None, help="Override think/browse time scale (default: 0.15 diagnostic, 1.0 full)")
    args = ap.parse_args()

    phases = {int(x.strip()) for x in args.phases.split(",") if x.strip()}
    run_id = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / f"{args.mode}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Durations by mode
    if args.mode == "full":
        ramp_step_s = 300.0      # 5 min each (8/16/32/64 = 20 min)
        steady_s = 3600.0        # 60 min
        idle_pause_s = 300.0     # 5 min pause
        burst_step_s = 300.0     # 5 min each (64/96/128/64 = 20 min)
        think_scale = 1.0 if args.think_scale is None else args.think_scale
    else:
        ramp_step_s = 25.0       # 25s each (8/16/32/64 = 100s)
        steady_s = 90.0          # 90s intense 64-shopper steady phase
        idle_pause_s = 45.0      # 45s active Group-B replacement churn
        burst_step_s = 35.0      # 35s each (64/96/128/64 = 140s)
        think_scale = 0.15 if args.think_scale is None else args.think_scale

    print(f"=== Cartesian Grocery GPU Benchmark ({args.mode}) -> {out_dir} ===", flush=True)
    sampler = TelemetrySampler(args.url, out_dir / "telemetry.csv")
    sampler.start()

    traces: list[TurnTrace] = []
    traces_lock = threading.Lock()
    summary: dict[str, Any] = {
        "run_id": run_id,
        "mode": args.mode,
        "url": args.url,
        "model": args.model,
        "simulated_layer": "Deterministic 20-item grocery catalog + isolated per-shopper cart (40ms simulated RTT); 100% real GPU LLM inference",
        "phases": {},
    }

    try:
        # Phase 0: Baseline & 8,192-token prefix calibration
        sampler.phase = "phase0_baseline"
        with urllib.request.urlopen(f"{args.url}/metrics", timeout=5) as resp:
            m0 = json.loads(resp.read().decode("utf-8"))
        sys_prefix, prefix_tokens = build_shared_prefix_for_target_tokens(args.url, args.model, 8192)
        summary["baseline"] = {
            "engine": m0.get("engine"),
            "hardware_static": m0.get("hardware_static"),
            "prefix_tokens_calibrated": prefix_tokens,
            "start_totals": m0.get("totals"),
            "start_conversation": m0.get("conversation"),
            "start_gaps": m0.get("gaps"),
        }
        print(f"[Phase 0] Baseline ready | commit={m0.get('engine',{}).get('commit')} | shared_prefix={prefix_tokens} tokens", flush=True)

        # Phase 1: Ramp (8 -> 16 -> 32 -> 64)
        if 1 in phases:
            ramp_summary = {}
            for n in (8, 16, 32, 64):
                sampler.phase = f"phase1_ramp_{n}"
                b0 = len(traces)
                t_st = time.perf_counter()
                run_shopper_wave(args.url, args.model, sys_prefix, n, ramp_step_s, f"phase1_ramp_{n}", think_scale, traces, traces_lock, seed_offset=100 * n)
                dur = time.perf_counter() - t_st
                s = summarize_phase(traces[b0:], dur)
                ramp_summary[str(n)] = s
                print(
                    f"[Phase 1 | Ramp {n:2d}] turns={s['turns']} ok={s['correct_turns_pct']}% "
                    f"fvis_p95={s['first_visible_token_p95_s']}s simple_p95={s['simple_completion_p95_s']}s "
                    f"complex_p95={s['complex_completion_p95_s']}s cache={s['cache_hit_pct']}%",
                    flush=True,
                )
            summary["phases"]["phase1_ramp"] = ramp_summary

        # Phase 2: Steady Load (64 shoppers)
        if 2 in phases:
            sampler.phase = "phase2_steady_64"
            b0 = len(traces)
            t_st = time.perf_counter()
            run_shopper_wave(args.url, args.model, sys_prefix, 64, steady_s, "phase2_steady_64", think_scale, traces, traces_lock, seed_offset=2000)
            dur = time.perf_counter() - t_st
            s2 = summarize_phase(traces[b0:], dur)
            summary["phases"]["phase2_steady_64"] = s2
            print(
                f"[Phase 2 | Steady 64] turns={s2['turns']} ({s2['correct_turns_per_min']}/min) ok={s2['correct_turns_pct']}% "
                f"tool_ok={s2['tool_args_correct_pct']}% fcard_p95={s2['first_product_card_p95_s']}s "
                f"fvis_p95={s2['first_visible_token_p95_s']}s simple_p95={s2['simple_completion_p95_s']}s "
                f"complex_p95={s2['complex_completion_p95_s']}s cache={s2['cache_hit_pct']}% blockers={s2['release_blockers']}",
                flush=True,
            )

        # Phase 3: Long Histories (12K..124K) + Short-Search Interference + Compaction Engram A/B + Isolation
        if 3 in phases:
            sampler.phase = "phase3_long_histories"
            b0 = len(traces)
            p3 = run_phase3_long_histories_and_isolation(args.url, args.model, sys_prefix, prefix_tokens, traces, traces_lock)
            summary["phases"]["phase3_long_histories"] = p3
            print(
                f"[Phase 3 | Long 12K-124K] long_ok={p3['long_correct']}/{p3['long_total']} | "
                f"short_p95 before={p3['short_search_before_p95_s']}s -> during={p3['short_search_during_long_p95_s']}s | "
                f"compaction_AB={json.dumps(p3['compaction_ab'])}",
                flush=True,
            )

        # Phase 4: Idle Return (32 pause -> 32 new -> 32 return)
        if 4 in phases:
            sampler.phase = "phase4_idle_return"
            p4 = run_phase4_idle_return(args.url, args.model, sys_prefix, idle_pause_s, think_scale, traces, traces_lock)
            summary["phases"]["phase4_idle_return"] = p4
            print(
                f"[Phase 4 | Idle Return] recall={p4['cart_recall_correct']}/{p4['returned_n']} "
                f"p50={p4['return_p50_s']}s p95={p4['return_p95_s']}s cache_med={p4['cache_hit_median_pct']}% min={p4['cache_hit_min_pct']}%",
                flush=True,
            )

        # Phase 5: Burst (64 -> 96 -> 128 -> 64)
        if 5 in phases:
            sampler.phase = "phase5_burst"
            p5 = run_phase5_burst(args.url, args.model, sys_prefix, burst_step_s, think_scale, traces, traces_lock)
            summary["phases"]["phase5_burst"] = p5
            print(f"[Phase 5 | Burst 64->96->128->64] {json.dumps(p5)}", flush=True)

        # End metrics snapshot
        with urllib.request.urlopen(f"{args.url}/metrics", timeout=5) as resp:
            m1 = json.loads(resp.read().decode("utf-8"))
        summary["end_metrics"] = {
            "totals": m1.get("totals"),
            "conversation": m1.get("conversation"),
            "gaps": m1.get("gaps"),
            "engine_preemptions": (m1.get("engine") or {}).get("preemptions"),
        }
    finally:
        sampler.stop()

    # Telemetry peak summary per phase
    tel_by_phase: dict[str, list[dict[str, Any]]] = {}
    for row in sampler.rows:
        tel_by_phase.setdefault(row["phase"], []).append(row)
    tel_summary = {}
    for ph, rows in tel_by_phase.items():
        def mx(k: str) -> Any:
            vs = [r[k] for r in rows if r[k] is not None]
            return max(vs) if vs else None
        def avg(k: str) -> Any:
            vs = [r[k] for r in rows if r[k] is not None]
            return round(sum(vs) / len(vs), 2) if vs else None
        tel_summary[ph] = {
            "samples": len(rows),
            "gpu_util_avg": avg("gpu_util"),
            "gpu_util_max": mx("gpu_util"),
            "vram_used_max_gb": mx("vram_used_gb"),
            "host_ram_max_gb": mx("host_ram_used_gb"),
            "swap_max_mb": mx("swap_used_mb"),
            "active_slots_avg": avg("active_slots"),
            "active_slots_max": mx("active_slots"),
            "queue_depth_max": mx("queue_depth"),
            "kv_used_tokens_max": mx("kv_used_tokens"),
            "conv_evictions_max": mx("conv_evictions"),
            "conv_restored_max": mx("conv_restored"),
            "preemptions_max": mx("preemptions"),
        }
    summary["telemetry_by_phase"] = tel_summary

    # Save raw traces & reproducible failures
    with (out_dir / "traces.jsonl").open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(asdict(t)) + "\n")
    failures = [asdict(t) for t in traces if not t.turn_correct or t.release_blocker]
    (out_dir / "failures.json").write_text(json.dumps(failures[:200], indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"=== COMPLETE | total_turns={len(traces)} | failures={len(failures)} | saved={out_dir} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
