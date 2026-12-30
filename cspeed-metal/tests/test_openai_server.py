"""End-to-end verification for cspeed-metal OpenAI-compatible HTTP API server."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from openai import OpenAI

ROOT = Path("/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal")
BIN = ROOT / "bin" / "cspeed-metal"
PORT = 8789
BASE = f"http://127.0.0.1:{PORT}"


def wait_for_health(timeout_s: float = 60.0) -> dict:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=2.0) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
        time.sleep(0.25)
    raise RuntimeError(f"Server did not become healthy within {timeout_s}s: {last_err}")


def get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=10.0) as r:
        assert r.status == 200, f"GET {path} returned {r.status}"
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    print(f"[test] Launching {BIN} serve on port {PORT}...")
    proc = subprocess.Popen(
        [
            str(BIN),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--model-alias",
            "cogitx-slm-moe",
            "--pack",
            "q4e3",
            "--max-context",
            "4096",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        health = wait_for_health(60.0)
        print(f"[PASS] GET /health -> status={health.get('status')}, dflash2={health.get('dflash2_loaded')}, load_ms={health.get('load_ms')}")
        assert health.get("status") == "ok"
        assert health.get("dflash2_loaded") is True

        models = get_json("/v1/models")
        model_ids = [m["id"] for m in models["data"]]
        print(f"[PASS] GET /v1/models -> {model_ids}")
        assert "cogitx-slm-moe" in model_ids

        client = OpenAI(base_url=f"{BASE}/v1", api_key="local-test")

        # 1. Non-streaming chat completion (reasoning_effort=none)
        resp1 = client.chat.completions.create(
            model="cogitx-slm-moe",
            messages=[
                {"role": "system", "content": "You are a concise Apple Silicon systems engineer."},
                {"role": "user", "content": "State in 2 short sentences why unified memory helps LLM inference."},
            ],
            max_tokens=96,
            temperature=0.0,
            extra_body={"reasoning_effort": "none"},
        )
        msg1 = resp1.choices[0].message.content or ""
        assert len(msg1.strip()) > 10, f"Expected non-empty content, got: {msg1!r}"
        print(f"[PASS] POST /v1/chat/completions (non-stream, effort=none): {resp1.usage.completion_tokens} tok")
        print(f"       reply: {msg1.strip()[:140]!r}")

        # 2. Multi-turn Prefix Cache Hit test (extending Turn 1 with Turn 2!)
        resp2 = client.chat.completions.create(
            model="cogitx-slm-moe",
            messages=[
                {"role": "system", "content": "You are a concise Apple Silicon systems engineer."},
                {"role": "user", "content": "State in 2 short sentences why unified memory helps LLM inference."},
                {"role": "assistant", "content": msg1},
                {"role": "user", "content": "Now give one bullet on 3-bit MoE weight quantization."},
            ],
            max_tokens=80,
            temperature=0.0,
            extra_body={"reasoning_effort": "none"},
        )
        raw2 = resp2.model_dump()
        cached_toks = (raw2.get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
        timings2 = raw2.get("timings") or {}
        print(
            f"[PASS] Multi-turn Prefix Cache Hit: prompt={resp2.usage.prompt_tokens}, "
            f"cached={cached_toks}, prefill_ms={timings2.get('prefill_ms')}, decode_tps={timings2.get('decode_tps')}"
        )
        assert cached_toks > 0, f"Expected cached_tokens > 0 on multi-turn prefix reuse, got {cached_toks}"

        # 3. Streaming SSE chat completion with reasoning_effort=medium (verifying reasoning_content + content + usage)
        t0 = time.perf_counter()
        ttft_ms = None
        streamed_reasoning = []
        streamed_content = []
        final_usage = None
        stream = client.chat.completions.create(
            model="cogitx-slm-moe",
            messages=[{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
            max_tokens=160,
            temperature=0.0,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"reasoning_effort": "medium"},
        )
        for chunk in stream:
            if chunk.usage is not None:
                final_usage = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            rc = getattr(delta, "reasoning_content", None)
            if rc:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                streamed_reasoning.append(rc)
            if delta.content:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                streamed_content.append(delta.content)
        r_text = "".join(streamed_reasoning)
        c_text = "".join(streamed_content)
        print(
            f"[PASS] Streaming SSE (effort=medium): ttft={ttft_ms:.1f} ms | "
            f"reasoning_chars={len(r_text)}, content_chars={len(c_text)}, usage={final_usage}"
        )
        print(f"       reasoning: {r_text.strip()[:100]!r}")
        print(f"       content  : {c_text.strip()[:120]!r}")
        assert len(r_text) > 0 or len(c_text) > 0, "Expected streamed reasoning or content"
        assert final_usage is not None and final_usage.completion_tokens > 0

        # 4. Raw /v1/completions + Basalt N-gram lookup check (code repeat prompt)
        code_prompt = (
            "def add_vectors(a, b):\n    return [x + y for x, y in zip(a, b)]\n\n"
            "# Repeat the exact function above verbatim:\n"
            "def add_vectors(a, b):\n"
        )
        comp = client.completions.create(
            model="cogitx-slm-moe",
            prompt=code_prompt,
            max_tokens=48,
            temperature=0.0,
        )
        comp_text = comp.choices[0].text
        print(f"[PASS] POST /v1/completions: {comp.usage.completion_tokens} tok -> {comp_text.strip()[:80]!r}")
        assert len(comp_text.strip()) > 0

        # 5. GET /metrics
        metrics = get_json("/metrics")
        print(
            f"[PASS] GET /metrics -> requests={metrics['requests_total']}, "
            f"gen_toks={metrics['generated_tokens_total']}, "
            f"cached_prompt_toks={metrics['cached_prompt_tokens_total']}, "
            f"ngram_hits={metrics['ngram_hits_total']}, "
            f"avg_decode_tps={metrics['avg_decode_tps']:.1f}"
        )
        assert metrics["requests_total"] == 4
        assert metrics["cached_prompt_tokens_total"] > 0
        print("\nALL OPENAI API SERVER END-TO-END TESTS PASSED!")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
