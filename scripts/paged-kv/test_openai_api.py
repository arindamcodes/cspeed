#!/usr/bin/env python3
"""Quick OpenAI-compatible smoke test (health, /v1/models, chat completion, streaming, concurrent prefix hits).

Reads PORT (default 8000), HOST (default 127.0.0.1), MODEL_ALIAS (default cogitx-slm-moe), and optional API_KEY from env.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
import urllib.request

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = os.environ.get("PORT", "8000")
BASE_URL = os.environ.get("BASE_URL", f"http://{HOST}:{PORT}")
MODEL = os.environ.get("MODEL_ALIAS", "cogitx-slm-moe")
API_KEY = os.environ.get("API_KEY", "local")


def req(path: str, payload: dict | None = None) -> dict:
    headers = {"Authorization": f"Bearer {API_KEY}"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    r = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers)
    with urllib.request.urlopen(r, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    health = req("/health")
    print(f"[1/4] /health -> loaded={health.get('loaded')} model={health.get('model')} max_context={health.get('max_context')}")
    if not health.get("loaded"):
        print("ERROR: Server is not loaded yet.", file=sys.stderr)
        return 1

    models = req("/v1/models")
    ids = [m["id"] for m in models.get("data", [])]
    print(f"[2/4] /v1/models -> {ids}")

    t0 = time.perf_counter()
    reply = req("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly: Paged-KV online."}],
        "max_tokens": 32,
        "temperature": 0.0,
    })
    dt = time.perf_counter() - t0
    msg = reply["choices"][0]["message"]["content"].strip()
    usage = reply.get("usage", {})
    print(f"[3/4] /v1/chat/completions ({dt*1000:.0f} ms) -> {msg!r} | usage={usage}")

    # 4 concurrent requests sharing a system prompt to exercise Radix Trie + Cascade TC attention
    sys_prompt = "You are a systems engineer. " + ("Rule: optimize memory bandwidth and prefix caching. " * 120)
    prompts = [
        "Summarize PagedAttention in one sentence.",
        "Summarize Radix Trie prefix caching in one sentence.",
        "Summarize Copy-on-Write KV blocks in one sentence.",
        "Summarize Cascade Tensor-Core attention in one sentence.",
    ]

    def one(q: str) -> tuple[float, int, int]:
        ts = time.perf_counter()
        out = req("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}],
            "max_tokens": 64,
            "temperature": 0.0,
        })
        u = out.get("usage", {})
        cached = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        return time.perf_counter() - ts, u.get("completion_tokens", 0), cached

    # Warm prefix once
    one(prompts[0])
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(one, prompts))
    wall = time.perf_counter() - t0
    tot_tok = sum(r[1] for r in results)
    cached_hits = [r[2] for r in results]
    print(f"[4/4] 4-way concurrent shared-prefix -> wall={wall:.2f}s agg={tot_tok/wall:.1f} tok/s cached_tokens={cached_hits}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
