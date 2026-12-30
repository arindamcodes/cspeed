#!/Users/arindamsarkarcogitx/Desktop/local_model_exps/.venv/bin/python3
"""Real-Time Streaming Decoding Checker for cspeed-metal OpenAI-Compatible API.

Examples:
  # 1. Against an already-running server (started via ./serve.sh):
  ./scripts/test_openai_stream.py --prompt "Write a lock-free ring buffer in C++20"

  # 2. One-command self-contained check (auto-starts server on a temp port & cleans up):
  ./scripts/test_openai_stream.py --auto-start --suite

  # 3. Interactive multi-turn streaming chat through the OpenAI SDK (tests prefix KV cache hits!):
  ./scripts/test_openai_stream.py --interactive
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from openai import OpenAI

ROOT = Path("/Users/arindamsarkarcogitx/Desktop/local_model_exps/cspeed-metal")
SERVE_SH = ROOT / "serve.sh"

DIM = "\033[2m"
BOLD = "\033[1m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RESET = "\033[0m"


def wait_for_health(base_root: str, timeout_s: float = 60.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_root}/health", timeout=2.0) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
        time.sleep(0.25)
    raise RuntimeError(f"Server at {base_root}/health did not start within {timeout_s}s: {last_err}")


def stream_chat_turn(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    reasoning_effort: str = "medium",
    show_thinking: bool = True,
    stop: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Stream one chat completion turn via OpenAI SDK and print real live decoding + timings."""
    t_start = time.perf_counter()
    t_first_tok: float | None = None
    t_last_tok = t_start
    in_thinking = False
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason: str | None = None

    extra_body: dict[str, Any] = {"reasoning_effort": reasoning_effort}
    kwargs: dict[str, Any] = dict(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra_body,
    )
    if stop:
        kwargs["stop"] = stop

    stream = client.chat.completions.create(**kwargs)
    for chunk in stream:
        raw = chunk.model_dump()
        if raw.get("usage"):
            usage = raw["usage"]
        if raw.get("timings"):
            timings = raw["timings"]
        choices = raw.get("choices") or []
        if not choices:
            continue
        c0 = choices[0]
        if c0.get("finish_reason"):
            finish_reason = c0["finish_reason"]
        delta = c0.get("delta") or {}
        r_d = delta.get("reasoning_content") or ""
        c_d = delta.get("content") or ""

        if r_d or c_d:
            now = time.perf_counter()
            if t_first_tok is None:
                t_first_tok = now
            t_last_tok = now

        if r_d:
            reasoning_parts.append(r_d)
            if show_thinking:
                if not in_thinking:
                    sys.stdout.write(f"{DIM}[thinking]\n")
                    in_thinking = True
                sys.stdout.write(r_d)
                sys.stdout.flush()

        if c_d:
            content_parts.append(c_d)
            if in_thinking:
                sys.stdout.write(f"{RESET}\n{GREEN}[answer]{RESET}\n")
                in_thinking = False
            sys.stdout.write(c_d)
            sys.stdout.flush()

    if in_thinking:
        sys.stdout.write(RESET)
    sys.stdout.write("\n")
    sys.stdout.flush()

    t_end = time.perf_counter()
    ttft_ms = ((t_first_tok - t_start) * 1000.0) if t_first_tok is not None else (t_end - t_start) * 1000.0
    gen_s = max(1e-6, t_last_tok - (t_first_tok or t_start))
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    wall_tps = ((comp_toks - 1) / gen_s) if comp_toks > 1 else 0.0

    server_tps = timings.get("decode_tps", 0.0)
    tok_per_step = timings.get("mean_tokens_per_step", 1.0)
    acc = timings.get("acceptance_rate", 0.0)
    ng = timings.get("ngram_hits", 0)

    print(
        f"{CYAN}[stream stats]{RESET} "
        f"TTFT={BOLD}{ttft_ms:.1f} ms{RESET} | "
        f"wall={BOLD}{wall_tps:.1f} tok/s{RESET} | "
        f"engine={BOLD}{server_tps:.1f} tok/s{RESET} | "
        f"tokens={comp_toks} (prompt={prompt_toks}, cached={cached_toks}) | "
        f"spec={tok_per_step:.2f} tok/step (acc={acc:.1f}%, ngram={ng}) | "
        f"finish={finish_reason}"
    )

    content = "".join(content_parts)
    # Sanity check: zero UTF-8 replacement mojibake and zero leaked Inkling-2 control tags
    assert "\ufffd" not in content, "Detected UTF-8 replacement character in streamed content!"
    for leaked in ("<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>"):
        assert leaked not in content, f"Leaked control tag {leaked} in streamed content!"

    return content, {
        "ttft_ms": ttft_ms,
        "wall_tps": wall_tps,
        "engine_tps": server_tps,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "reasoning_len": len("".join(reasoning_parts)),
        "content_len": len(content),
    }


def run_suite(client: OpenAI, model: str, show_thinking: bool) -> None:
    print(f"\n{BOLD}=== [1/4] Direct Code Generation (effort=none, temp=0.0) ==={RESET}")
    stream_chat_turn(
        client,
        model,
        [{"role": "user", "content": "Write a concise Python quicksort implementation and state its average & worst-case complexity."}],
        max_tokens=220,
        temperature=0.0,
        reasoning_effort="none",
        show_thinking=show_thinking,
    )

    print(f"\n{BOLD}=== [2/4] Reasoning + Final Answer Split (effort=medium, temp=0.0) ==={RESET}")
    stream_chat_turn(
        client,
        model,
        [{"role": "user", "content": "A GPU has 129.1 GB/s memory bandwidth and reads 1.15 GB of active MoE weights per token. What is the theoretical decode ceiling in tok/s? Show a brief answer."}],
        max_tokens=320,
        temperature=0.0,
        reasoning_effort="medium",
        show_thinking=show_thinking,
    )

    print(f"\n{BOLD}=== [3/4] Multi-Turn Prefix KV Cache Reuse (Turn 1 -> Turn 2) ==={RESET}")
    sys_msg = (
        "You are an expert Apple Silicon GPU systems engineer. "
        "Keep every answer under 3 crisp bullet points using exact technical terms."
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Why does 3-bit MoE + 4-bit attention quantization speed up decode on M5?"},
    ]
    print(f"{YELLOW}-- Turn 1 (cold prompt) --{RESET}")
    ans1, s1 = stream_chat_turn(client, model, msgs, max_tokens=140, temperature=0.0, reasoning_effort="none", show_thinking=False)
    msgs.append({"role": "assistant", "content": ans1})
    msgs.append({"role": "user", "content": "Now explain how NVFP4 KV cache helps 64K context in 2 bullets."})
    print(f"{YELLOW}-- Turn 2 (prefix cache hit) --{RESET}")
    _, s2 = stream_chat_turn(client, model, msgs, max_tokens=140, temperature=0.0, reasoning_effort="none", show_thinking=False)
    print(f"{GREEN}[prefix-cache check] Turn 2 cached {s2['cached_tokens']}/{s2['prompt_tokens']} prompt tokens!{RESET}")

    print(f"\n{BOLD}=== [4/4] Basalt N-gram + Speculative Code Edit (effort=none, temp=0.0) ==={RESET}")
    code_snippet = (
        "def compute_attention_scores(q, k, scale):\n"
        "    scores = (q @ k.T) * scale\n"
        "    return scores\n"
    )
    stream_chat_turn(
        client,
        model,
        [{
            "role": "user",
            "content": f"Repeat this exact function verbatim and add a `softcap=30.0` parameter using tanh softcapping:\n```python\n{code_snippet}```",
        }],
        max_tokens=160,
        temperature=0.0,
        reasoning_effort="none",
        show_thinking=False,
    )


def run_interactive(client: OpenAI, model: str, max_tokens: int, temperature: float, effort: str, show_thinking: bool) -> None:
    print(f"{BOLD}Interactive OpenAI Streaming Chat ({model}) — type 'exit' or 'reset'{RESET}")
    messages: list[dict[str, str]] = []
    while True:
        try:
            user_in = input(f"\n{BOLD}you> {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_in:
            continue
        if user_in.lower() in ("exit", "quit"):
            break
        if user_in.lower() == "reset":
            messages.clear()
            print(f"{DIM}(conversation history cleared){RESET}")
            continue
        messages.append({"role": "user", "content": user_in})
        reply, _ = stream_chat_turn(
            client, model, messages,
            max_tokens=max_tokens, temperature=temperature,
            reasoning_effort=effort, show_thinking=show_thinking,
        )
        messages.append({"role": "assistant", "content": reply})


def main() -> int:
    ap = argparse.ArgumentParser(description="Test real streaming decoding through the cspeed-metal OpenAI API")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI API base URL")
    ap.add_argument("--api-key", default="local", help="Bearer API key")
    ap.add_argument("--model", default="inkling2-mini", help="Model alias")
    ap.add_argument("--prompt", default="", help="Single prompt to stream")
    ap.add_argument("--system", default="", help="Optional system message")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="medium", choices=["none", "minimal", "low", "medium", "high"])
    ap.add_argument("--hide-thinking", action="store_true", help="Hide reasoning_content trace during streaming")
    ap.add_argument("--suite", action="store_true", help="Run 4-scenario real decoding test suite")
    ap.add_argument("--interactive", action="store_true", help="Interactive multi-turn streaming chat")
    ap.add_argument("--auto-start", action="store_true", help="Auto-start serve.sh on a temporary port and stop it on exit")
    ap.add_argument("--port", type=int, default=8091, help="Port used when --auto-start is enabled")
    args = ap.parse_args()

    proc: subprocess.Popen | None = None
    base_url = args.url.rstrip("/")
    base_root = base_url[:-3] if base_url.endswith("/v1") else base_url

    try:
        if args.auto_start:
            base_root = f"http://127.0.0.1:{args.port}"
            base_url = f"{base_root}/v1"
            print(f"{DIM}[auto-start] Launching {SERVE_SH} on port {args.port}...{RESET}")
            env = dict(**__import__("os").environ)
            env["PORT"] = str(args.port)
            env["HOST"] = "127.0.0.1"
            proc = subprocess.Popen(
                [str(SERVE_SH)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        health = wait_for_health(base_root, timeout_s=60.0)
        print(
            f"{GREEN}[connected]{RESET} {base_url} | pack={BOLD}{health.get('pack')}{RESET} | "
            f"kv={health.get('kv_format')} ({health.get('kv_cache_mib')} MiB, max_ctx={health.get('max_context')}) | "
            f"DFlash2={health.get('dflash2_loaded')} | N-gram={health.get('ngram_enabled')}"
        )

        client = OpenAI(base_url=base_url, api_key=args.api_key)

        if args.interactive:
            run_interactive(client, args.model, args.max_tokens, args.temperature, args.reasoning_effort, not args.hide_thinking)
        elif args.suite or not args.prompt:
            run_suite(client, args.model, not args.hide_thinking)
        else:
            msgs: list[dict[str, str]] = []
            if args.system:
                msgs.append({"role": "system", "content": args.system})
            msgs.append({"role": "user", "content": args.prompt})
            stream_chat_turn(
                client,
                args.model,
                msgs,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
                show_thinking=not args.hide_thinking,
            )
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
