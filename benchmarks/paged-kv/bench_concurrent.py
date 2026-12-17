#!/usr/bin/env python3
"""Concurrent multi-user benchmark harness for Stock Basalt v0.8.0 vs MAX-style Paged-KV Basalt.

Measures TTFT (p50/p95/mean), aggregate & per-user decode tok/s, prompt cache hit rate,
wall-clock throughput, peak GPU VRAM, and greedy output parity across concurrency levels.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, asdict


SYSTEM_PROMPT_BLOCK = (
    "You are cogitx-slm-moe, an enterprise engineering and systems architecture assistant. "
    "Follow strict JSON schemas for tool invocations, cite exact module names, preserve backward compatibility, "
    "and analyze concurrency, latency, memory bandwidth, cache hierarchy, and distributed fault tolerance.\n\n"
    "=== AVAILABLE TOOLS & INTERNAL POLICIES ===\n"
) + "\n".join(
    f"Policy {i:03d}: For service cluster-{i % 16:02d}, enforce p99 latency SLO <= {120 + (i % 5) * 20}ms, "
    f"idempotent retry backoff with jitter, structured telemetry fields (trace_id, tenant_id, kv_blocks_shared, "
    f"cache_evictions, cow_copies), and strict read-only isolation for production model weights and active endpoints."
    for i in range(1, 140)
)

USER_QUESTIONS = [
    "Explain in 4 concise bullet points how block-table PagedAttention eliminates internal KV fragmentation.",
    "Compare LRU and LFU leaf-first eviction in a Radix Trie prefix cache for multi-tenant LLM serving.",
    "Why does Copy-on-Write (CoW) forking matter when two agentic runs diverge mid-block?",
    "Summarize the VRAM savings when 16 concurrent requests share an 8,000-token system prompt at INT8 KV.",
    "How do hybrid models with both full-attention and sliding-window layers handle prefix cache restoration?",
    "List 3 bottlenecks that happen when concurrent users share a single Blackwell GPU with MoE offloading.",
    "Explain why aligning KV block size to 32 tokens matches 32-lane CUDA warp tiles cleanly.",
    "What is the difference between continuous batching and static batching for tail latency (p95 TTFT)?",
    "Describe cascading leaf eviction in a compact Radix Trie and why parent nodes cannot be evicted first.",
    "How does deduplicating identical concurrent prefix blocks save memory during traffic bursts?",
    "Outline a minimal benchmarking methodology to compare stock vs paged-KV inference engines fairly.",
    "Explain how CUDA graphs can replay without re-capture when physical KV blocks are updated via a device block table.",
    "What metrics best distinguish prefill-bound TTFT improvements from decode-bound bandwidth limits?",
    "Compare host-RAM checkpoint restoration against zero-copy VRAM block-table prefix sharing.",
    "Why is separating active sequence refcounts from radix-tree membership useful for eviction safety?",
    "Give 4 concise recommendations for sizing max-running slots on a 31 GiB unified-memory RTX Spark laptop.",
]


@dataclass
class ReqMetrics:
    req_id: int
    ok: bool
    error: str
    ttft_ms: float
    total_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    decode_tps: float
    text_preview: str


class VramMonitor:
    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.peak_mib = 0
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=2,
                ).strip()
                mib = int(out.splitlines()[0].strip())
                self.samples.append(mib)
                if mib > self.peak_mib:
                    self.peak_mib = mib
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)


def send_chat_streaming(
    base_url: str,
    model: str,
    system_prompt: str,
    user_msg: str,
    req_id: int,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
) -> ReqMetrics:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    chunks: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                usage = obj.get("usage")
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                    details = usage.get("prompt_tokens_details") or {}
                    cached_tokens = int(details.get("cached_tokens", cached_tokens))
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning_content") or ""
                    if tok:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks.append(tok)
        t1 = time.perf_counter()
        ttft_ms = ((first_tok_t or t1) - t0) * 1000.0
        total_ms = (t1 - t0) * 1000.0
        gen_s = max(1e-6, t1 - (first_tok_t or t0))
        decode_tps = completion_tokens / gen_s if completion_tokens > 0 else 0.0
        return ReqMetrics(
            req_id=req_id,
            ok=True,
            error="",
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            decode_tps=decode_tps,
            text_preview="".join(chunks)[:120].replace("\n", " "),
        )
    except Exception as exc:
        return ReqMetrics(
            req_id=req_id,
            ok=False,
            error=str(exc),
            ttft_ms=0.0,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=0,
            cached_tokens=0,
            completion_tokens=0,
            decode_tps=0.0,
            text_preview="",
        )


def run_concurrency_wave(
    base_url: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
    system_prompt: str,
    warmup: bool,
) -> dict:
    if warmup:
        w = send_chat_streaming(
            base_url, model, system_prompt, "Reply with the single word READY.", -1, 64, 0.0, "none"
        )
        print(
            f"  [warmup] ok={w.ok} ttft={w.ttft_ms:.1f}ms prompt={w.prompt_tokens} "
            f"cached={w.cached_tokens} out={w.completion_tokens}"
        )

    mon = VramMonitor()
    mon.start()
    t_wave0 = time.perf_counter()
    results: list[ReqMetrics] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(
                send_chat_streaming,
                base_url,
                model,
                system_prompt,
                USER_QUESTIONS[i % len(USER_QUESTIONS)] + f" [user #{i}]",
                i,
                max_tokens,
                temperature,
                reasoning_effort,
            )
            for i in range(concurrency)
        ]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    wall_s = time.perf_counter() - t_wave0
    mon.stop()

    ok_res = [r for r in results if r.ok]
    ttfts = sorted(r.ttft_ms for r in ok_res)
    tot_out = sum(r.completion_tokens for r in ok_res)
    tot_in = sum(r.prompt_tokens for r in ok_res)
    tot_cached = sum(r.cached_tokens for r in ok_res)

    summary = {
        "concurrency": concurrency,
        "ok": len(ok_res),
        "failed": len(results) - len(ok_res),
        "wall_s": round(wall_s, 3),
        "ttft_p50_ms": round(statistics.median(ttfts), 1) if ttfts else 0.0,
        "ttft_p95_ms": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 1) if ttfts else 0.0,
        "ttft_mean_ms": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
        "agg_decode_tps": round(tot_out / max(1e-6, wall_s), 1),
        "mean_user_tps": round(statistics.mean(r.decode_tps for r in ok_res), 1) if ok_res else 0.0,
        "total_prompt_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "cache_hit_pct": round(100.0 * tot_cached / tot_in, 1) if tot_in > 0 else 0.0,
        "total_completion_tokens": tot_out,
        "peak_vram_mib": mon.peak_mib,
        "requests": [asdict(r) for r in sorted(results, key=lambda x: x.req_id)],
    }
    print(
        f"  [C={concurrency:2d}] ok={summary['ok']}/{concurrency} wall={summary['wall_s']:5.2f}s | "
        f"TTFT p50={summary['ttft_p50_ms']:6.1f}ms p95={summary['ttft_p95_ms']:6.1f}ms | "
        f"agg={summary['agg_decode_tps']:6.1f} tok/s (user={summary['mean_user_tps']:5.1f}) | "
        f"cached={summary['cache_hit_pct']:5.1f}% | peak_vram={summary['peak_vram_mib']} MiB"
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="cogitx-slm-moe")
    ap.add_argument("--label", default="run")
    ap.add_argument("--levels", default="1,4,8,16")
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    print(f"=== Benchmark [{args.label}] url={args.url} levels={levels} max_tokens={args.max_tokens} ===")
    waves = []
    for idx, c in enumerate(levels):
        waves.append(
            run_concurrency_wave(
                args.url,
                args.model,
                c,
                args.max_tokens,
                args.temperature,
                args.reasoning_effort,
                SYSTEM_PROMPT_BLOCK,
                warmup=(idx == 0),
            )
        )
    report = {"label": args.label, "url": args.url, "waves": waves}
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
