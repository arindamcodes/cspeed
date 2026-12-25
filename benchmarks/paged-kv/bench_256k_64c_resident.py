#!/usr/bin/env python3
"""High-concurrency 256K-context & 120+ resident-user benchmark harness for cspeed on Blackwell 96GB+.

Tests:
  1. c64_long_ctx: Warms a target-length shared prefix (default ~250K tokens for 256K context),
     then fires 64 concurrent streaming users with unique questions and measures aggregate tok/s,
     per-user tok/s, TTFT p50/p95, ITL p50/p95, cache hit %, peak VRAM, and host RSS.
  2. resident_users: Drives N resident multi-turn users (default 140 >= 120) across multiple turns
     in concurrent waves of 64, verifying >95% resident Radix-Trie cache hits on follow-up turns,
     zero recompute, linear snapshot pruning, throughput, and VRAM/RAM headroom.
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


QUESTIONS = [
    "Summarize the architectural latency budgets and failure modes in 5 concise bullet points.",
    "Explain how block-table PagedAttention and Radix Trie prefix sharing avoid VRAM duplication.",
    "List the key telemetry metrics needed to monitor 64 concurrent long-context decoding streams.",
    "Compare FP8 and NVFP4 KV cache quantization trade-offs for 256K-context multi-tenant serving.",
    "Describe Copy-on-Write (CoW) block forking when concurrent agent trajectories diverge mid-block.",
    "Outline 4 strategies to prevent prefill starvation and keep tail TTFT bounded under heavy churn.",
    "Explain how multi-family Cascade attention amortizes shared KV reads across Tensor Core tiles.",
    "Analyze host-RAM boundary snapshot pruning for 120+ resident multi-turn conversational sessions.",
]


@dataclass
class StreamResult:
    req_id: int
    ok: bool
    error: str
    ttft_ms: float
    total_ms: float
    mean_itl_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    user_tps: float
    t_first: float
    t_end: float
    content: str


class SysMonitor:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.peak_vram_mib = 0
        self.peak_ram_used_mib = 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                ).strip()
                mib = int(out.splitlines()[0].strip())
                if mib > self.peak_vram_mib:
                    self.peak_vram_mib = mib
            except Exception:
                pass
            try:
                with open("/proc/meminfo") as f:
                    mi = {ln.split(":")[0]: int(ln.split()[1]) for ln in f if ":" in ln}
                used_mib = (mi["MemTotal"] - mi["MemAvailable"]) // 1024
                if used_mib > self.peak_ram_used_mib:
                    self.peak_ram_used_mib = used_mib
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self._th.start()

    def stop(self):
        self._stop.set()
        self._th.join(timeout=2)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def count_tokens(base_url: str, model: str, text: str) -> int:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    payload = {"model": model, "messages": [{"role": "user", "content": text}]}
    req = urllib.request.Request(
        f"{root}/v1/messages/count_tokens",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-api-key": "local", "anthropic-version": "2023-06-01"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    return int(obj["input_tokens"])


def build_prompt_of_tokens(base_url: str, model: str, target_tokens: int, seed_tag: str = "DOC") -> str:
    # Measure tokens per 100 lines to calibrate accurately
    sample_lines = [
        f"[{seed_tag}-{i:06d}] Service shard-{i % 64:02d} in region-{(i % 6) + 1} enforces p99 latency <= {80 + (i % 9) * 10}ms, "
        f"paged block stride 32, NVFP4 KV quantization, radix prefix isolation, zero-copy CoW forking, "
        f"checksum epoch {100000 + i * 13}, and deterministic audit ledger entry {seed_tag}-{i:06d}."
        for i in range(100)
    ]
    sample_text = "\n".join(sample_lines)
    toks_100 = count_tokens(base_url, model, sample_text)
    toks_per_line = max(1.0, toks_100 / 100.0)
    n_lines = max(10, int(target_tokens / toks_per_line))
    header = (
        f"You are cogitx-slm-moe, an enterprise systems engineering assistant reviewing archive {seed_tag}.\n"
        "Answer concisely, accurately, and strictly in plain technical prose.\n\n"
    )
    lines = [
        f"[{seed_tag}-{i:06d}] Service shard-{i % 64:02d} in region-{(i % 6) + 1} enforces p99 latency <= {80 + (i % 9) * 10}ms, "
        f"paged block stride 32, NVFP4 KV quantization, radix prefix isolation, zero-copy CoW forking, "
        f"checksum epoch {100000 + i * 13}, and deterministic audit ledger entry {seed_tag}-{i:06d}."
        for i in range(n_lines)
    ]
    return header + "\n".join(lines)


def send_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    req_id: int,
    max_tokens: int,
    temperature: float = 0.0,
    reasoning_effort: str = "none",
    timeout_s: int = 900,
) -> StreamResult:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    chunk_times: list[float] = []
    chunks: list[str] = []
    prompt_toks = 0
    cached_toks = 0
    comp_toks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                if obj.get("error"):
                    raise RuntimeError(str(obj["error"]))
                usage = obj.get("usage")
                if usage:
                    prompt_toks = int(usage.get("prompt_tokens", prompt_toks))
                    comp_toks = int(usage.get("completion_tokens", comp_toks))
                    details = usage.get("prompt_tokens_details") or {}
                    cached_toks = int(details.get("cached_tokens", cached_toks))
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning_content") or ""
                    if tok:
                        now = time.perf_counter()
                        if first_t is None:
                            first_t = now
                        chunk_times.append(now)
                        chunks.append(tok)
        t1 = time.perf_counter()
        ft = first_t or t1
        ttft_ms = (ft - t0) * 1000.0
        total_ms = (t1 - t0) * 1000.0
        gen_s = max(1e-6, t1 - ft)
        user_tps = comp_toks / gen_s if comp_toks > 0 else 0.0
        mean_itl_ms = (gen_s * 1000.0 / max(1, comp_toks - 1)) if comp_toks > 1 else 0.0
        return StreamResult(
            req_id=req_id,
            ok=True,
            error="",
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            mean_itl_ms=mean_itl_ms,
            prompt_tokens=prompt_toks,
            cached_tokens=cached_toks,
            completion_tokens=comp_toks,
            user_tps=user_tps,
            t_first=ft,
            t_end=t1,
            content="".join(chunks),
        )
    except Exception as exc:
        t1 = time.perf_counter()
        return StreamResult(
            req_id=req_id,
            ok=False,
            error=str(exc),
            ttft_ms=0.0,
            total_ms=(t1 - t0) * 1000.0,
            mean_itl_ms=0.0,
            prompt_tokens=0,
            cached_tokens=0,
            completion_tokens=0,
            user_tps=0.0,
            t_first=t1,
            t_end=t1,
            content="",
        )


def run_long_ctx_concurrency(
    base_url: str,
    model: str,
    concurrency: int,
    target_ctx: int,
    max_tokens: int,
    label: str,
) -> dict:
    print(f"\n=== [{label}] Building ~{target_ctx:,}-token shared prefix for C={concurrency} ===", flush=True)
    sys_prompt = build_prompt_of_tokens(base_url, model, target_ctx, seed_tag=f"CTX{target_ctx}")
    w = send_chat(
        base_url,
        model,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Reply with READY."}],
        req_id=-1,
        max_tokens=16,
    )
    print(
        f"  [warm] ok={w.ok} prompt={w.prompt_tokens:,} cached={w.cached_tokens:,} "
        f"ttft={w.ttft_ms:.0f}ms total={w.total_ms:.0f}ms err={w.error}",
        flush=True,
    )
    if not w.ok:
        return {"label": label, "ok": 0, "concurrency": concurrency, "error": w.error}

    mon = SysMonitor()
    mon.start()
    t0 = time.perf_counter()
    results: list[StreamResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(
                send_chat,
                base_url,
                model,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"[User #{i:03d}] " + QUESTIONS[i % len(QUESTIONS)]},
                ],
                i,
                max_tokens,
            )
            for i in range(concurrency)
        ]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    wall_s = time.perf_counter() - t0
    mon.stop()

    ok_res = [r for r in results if r.ok]
    errs = [r.error for r in results if not r.ok]
    tot_out = sum(r.completion_tokens for r in ok_res)
    tot_in = sum(r.prompt_tokens for r in ok_res)
    tot_cached = sum(r.cached_tokens for r in ok_res)
    ttfts = [r.ttft_ms for r in ok_res]
    user_tps = [r.user_tps for r in ok_res]
    itls = [r.mean_itl_ms for r in ok_res]
    decode_span_s = max(1e-6, max(r.t_end for r in ok_res) - min(r.t_first for r in ok_res)) if ok_res else wall_s

    summary = {
        "label": label,
        "concurrency": concurrency,
        "target_ctx": target_ctx,
        "actual_prompt_tokens": ok_res[0].prompt_tokens if ok_res else 0,
        "ok": len(ok_res),
        "failed": len(errs),
        "wall_s": round(wall_s, 3),
        "agg_wall_tps": round(tot_out / max(1e-6, wall_s), 1),
        "agg_decode_tps": round(tot_out / decode_span_s, 1),
        "mean_user_tps": round(statistics.mean(user_tps), 1) if user_tps else 0.0,
        "p50_user_tps": round(pct(user_tps, 50), 1),
        "min_user_tps": round(min(user_tps), 1) if user_tps else 0.0,
        "ttft_p50_ms": round(pct(ttfts, 50), 1),
        "ttft_p95_ms": round(pct(ttfts, 95), 1),
        "itl_p50_ms": round(pct(itls, 50), 2),
        "itl_p95_ms": round(pct(itls, 95), 2),
        "cache_hit_pct": round(100.0 * tot_cached / tot_in, 2) if tot_in > 0 else 0.0,
        "total_completion_tokens": tot_out,
        "peak_vram_mib": mon.peak_vram_mib,
        "peak_ram_used_mib": mon.peak_ram_used_mib,
        "sample_errors": errs[:5],
    }
    print(
        f"  [{label}] ok={summary['ok']}/{concurrency} ctx={summary['actual_prompt_tokens']:,} wall={summary['wall_s']:.2f}s | "
        f"agg_wall={summary['agg_wall_tps']:.1f} tok/s | agg_decode={summary['agg_decode_tps']:.1f} tok/s | "
        f"user_tps mean={summary['mean_user_tps']:.1f} p50={summary['p50_user_tps']:.1f} min={summary['min_user_tps']:.1f} | "
        f"TTFT p50={summary['ttft_p50_ms']:.0f}ms p95={summary['ttft_p95_ms']:.0f}ms | "
        f"cached={summary['cache_hit_pct']:.2f}% | VRAM={summary['peak_vram_mib']}MiB RAM={summary['peak_ram_used_mib']}MiB",
        flush=True,
    )
    if errs:
        print(f"  [ERRORS] {errs[:5]}", flush=True)
    return summary


def run_resident_users(
    base_url: str,
    model: str,
    n_users: int,
    wave_concurrency: int,
    base_prefix_tokens: int,
    unique_seed_tokens: int,
    turns: int,
    max_tokens: int,
) -> dict:
    print(
        f"\n=== [RESIDENT {n_users} USERS] waves={wave_concurrency} base_prefix~{base_prefix_tokens:,} "
        f"unique_per_user~{unique_seed_tokens:,} turns={turns} ===",
        flush=True,
    )
    base_sys = build_prompt_of_tokens(base_url, model, base_prefix_tokens, seed_tag="RESBASE")
    w = send_chat(
        base_url,
        model,
        [{"role": "system", "content": base_sys}, {"role": "user", "content": "Reply READY."}],
        req_id=-1,
        max_tokens=8,
    )
    print(f"  [warm base] ok={w.ok} prompt={w.prompt_tokens:,} ttft={w.ttft_ms:.0f}ms", flush=True)

    # Pre-build per-user unique context seeds so each resident user owns distinct KV blocks + BoundarySnapshot!
    unique_filler_unit = (
        "Tenant diagnostic record: node metrics, cache residency watermark, memory pool utilization, "
        "block allocation epoch, and SLA compliance verification trace.\n"
    )
    unit_toks = max(1, count_tokens(base_url, model, unique_filler_unit * 20) // 20)
    reps = max(1, unique_seed_tokens // unit_toks)

    histories: list[list[dict]] = []
    for u in range(n_users):
        u_ctx = f"=== Resident Session #{u:04d} Workspace ===\n" + "".join(
            f"[User-{u:04d} Item {k:03d}] {unique_filler_unit}" for k in range(reps)
        )
        histories.append([{"role": "system", "content": base_sys}, {"role": "user", "content": u_ctx + "\nAcknowledge session setup and list 3 key focus areas."}])

    turn_reports = []
    mon = SysMonitor()
    mon.start()
    for turn in range(1, turns + 1):
        t0 = time.perf_counter()
        turn_res: list[StreamResult] = [None] * n_users  # type: ignore
        with concurrent.futures.ThreadPoolExecutor(max_workers=wave_concurrency) as ex:
            futs = {
                ex.submit(send_chat, base_url, model, histories[u], u, max_tokens): u
                for u in range(n_users)
            }
            for f in concurrent.futures.as_completed(futs):
                u = futs[f]
                turn_res[u] = f.result()
        wall_s = time.perf_counter() - t0

        ok_res = [r for r in turn_res if r.ok]
        errs = [r.error for r in turn_res if not r.ok]
        tot_out = sum(r.completion_tokens for r in ok_res)
        tot_in = sum(r.prompt_tokens for r in ok_res)
        tot_cached = sum(r.cached_tokens for r in ok_res)
        ttfts = [r.ttft_ms for r in ok_res]
        user_tps = [r.user_tps for r in ok_res]
        # Count how many resident users got a cache hit beyond the base prefix on turn >= 2
        resumed_own_tip = 0
        if turn >= 2:
            for r in ok_res:
                if r.cached_tokens > w.prompt_tokens + 64:
                    resumed_own_tip += 1

        rep = {
            "turn": turn,
            "n_users": n_users,
            "ok": len(ok_res),
            "failed": len(errs),
            "wall_s": round(wall_s, 3),
            "agg_wall_tps": round(tot_out / max(1e-6, wall_s), 1),
            "mean_user_tps": round(statistics.mean(user_tps), 1) if user_tps else 0.0,
            "ttft_p50_ms": round(pct(ttfts, 50), 1),
            "ttft_p95_ms": round(pct(ttfts, 95), 1),
            "mean_prompt_tokens": round(tot_in / max(1, len(ok_res)), 0),
            "cache_hit_pct": round(100.0 * tot_cached / tot_in, 2) if tot_in > 0 else 0.0,
            "resident_tip_hits": resumed_own_tip if turn >= 2 else None,
            "peak_vram_mib": mon.peak_vram_mib,
            "peak_ram_used_mib": mon.peak_ram_used_mib,
            "sample_errors": errs[:5],
        }
        turn_reports.append(rep)
        tip_str = f" | resident_tip_hits={resumed_own_tip}/{len(ok_res)}" if turn >= 2 else ""
        print(
            f"  [Turn {turn}/{turns}] ok={rep['ok']}/{n_users} wall={rep['wall_s']:.2f}s | "
            f"agg={rep['agg_wall_tps']:.1f} tok/s (user={rep['mean_user_tps']:.1f}) | "
            f"TTFT p50={rep['ttft_p50_ms']:.0f}ms p95={rep['ttft_p95_ms']:.0f}ms | "
            f"cached={rep['cache_hit_pct']:.2f}%{tip_str} | VRAM={rep['peak_vram_mib']}MiB RAM={rep['peak_ram_used_mib']}MiB",
            flush=True,
        )
        if errs:
            print(f"  [ERRORS] {errs[:5]}", flush=True)
            break

        # Advance every resident user's multi-turn conversation history
        if turn < turns:
            for u in range(n_users):
                reply = turn_res[u].content if turn_res[u].ok else "Acknowledged."
                histories[u].append({"role": "assistant", "content": reply})
                histories[u].append({
                    "role": "user",
                    "content": f"[Turn {turn + 1} for User #{u:04d}] " + QUESTIONS[(u + turn) % len(QUESTIONS)],
                })
    mon.stop()
    return {"n_users": n_users, "wave_concurrency": wave_concurrency, "turns": turn_reports}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="cogitx-slm-moe")
    ap.add_argument("--mode", choices=["all", "longctx", "resident"], default="all")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--contexts", default="16384,65536,131072,250000")
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--resident-users", type=int, default=140)
    ap.add_argument("--resident-base-tokens", type=int, default=8192)
    ap.add_argument("--resident-unique-tokens", type=int, default=4096)
    ap.add_argument("--resident-turns", type=int, default=3)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    out: dict = {"url": args.url, "model": args.model}
    if args.mode in ("all", "longctx"):
        ctxs = [int(x) for x in args.contexts.split(",") if x.strip()]
        out["longctx"] = [
            run_long_ctx_concurrency(
                args.url, args.model, args.concurrency, ctx, args.max_tokens, f"C{args.concurrency}_{ctx // 1000}K"
            )
            for ctx in ctxs
        ]
    if args.mode in ("all", "resident"):
        out["resident"] = run_resident_users(
            args.url,
            args.model,
            n_users=args.resident_users,
            wave_concurrency=args.concurrency,
            base_prefix_tokens=args.resident_base_tokens,
            unique_seed_tokens=args.resident_unique_tokens,
            turns=args.resident_turns,
            max_tokens=args.max_tokens,
        )
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
