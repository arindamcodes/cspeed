"""Unified CLI for cspeed-metal-native (Pure Metal 4 C++20 Apple Silicon Engine).

Commands:
  cspeed-metal serve   Launch OpenAI-compatible HTTP API server (/v1/chat/completions)
  cspeed-metal chat    Interactive multi-turn streaming terminal chat (with prefix cache!)
  cspeed-metal run     One-shot streaming prompt generation
  cspeed-metal bench   Run T=1 + Hybrid N-gram + Native DFlash2 + per-stage GPU profiler
  cspeed-metal pack    Convert MLX checkpoint into zero-copy .cspeed-m5 pack
  cspeed-metal info    Display Apple Silicon Metal 4 capabilities & installed packs
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from cspeed_metal.server import (
    DEFAULT_DFLASH_PACK,
    DEFAULT_MODEL_DIR,
    DEFAULT_PACK_Q4E2,
    DEFAULT_PACK_Q4E3,
    DEFAULT_PACK_Q4E3_V2,
    DEFAULT_SHADER_PATH,
    EngineState,
    IncrementalTokenDecoder,
    Inkling2OutputParser,
    ServerConfig,
    resolve_pack_path,
    run_server,
)

DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
RESET = "\033[0m"


def _add_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--pack",
        default="q4e3-v2",
        help="Weight pack: 'q4e3-v2' (Basalt Superblock v2 3-bit MoE, default), 'q4e3-v1', 'q4e2', or .cspeed path",
    )
    p.add_argument("--dflash-pack", default=str(DEFAULT_DFLASH_PACK))
    p.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--max-context", type=int, default=16384)
    p.add_argument("--kv-format", default="nvfp4", choices=["fp16", "int8", "nvfp4"],
                   help="Full-attention KV cache format: nvfp4 (default fastest, 64K in 0.78 GiB), int8, fp16")
    p.add_argument("--no-dflash2", action="store_true", help="Disable Native DFlash2 drafter")
    p.add_argument("--no-ngram", action="store_true", help="Disable Basalt N-gram lookup drafter")
    p.add_argument("--verify-k", type=int, default=4, help="Speculative verify width (1..7)")
    p.add_argument("--draft-block", type=int, default=8, help="DFlash2 bidirectional block size (4..8)")


def _make_state(args) -> EngineState:
    cfg = ServerConfig(
        pack_path=resolve_pack_path(args.pack),
        dflash_path=args.dflash_pack,
        shader_path=str(DEFAULT_SHADER_PATH),
        model_dir=args.model_dir,
        max_context=args.max_context,
        kv_format=args.kv_format,
        use_dflash2=not args.no_dflash2,
        use_ngram=not args.no_ngram,
        verify_k=args.verify_k,
        draft_block=args.draft_block,
    )
    return EngineState(cfg)


def _stream_turn(
    st_engine: EngineState,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    show_thinking: bool,
) -> tuple[str, object]:
    prompt_ids, initial_mode = st_engine.build_chat_prompt_ids(messages, reasoning_effort)
    opts = st_engine.make_options(max_tokens, temperature, top_p, 0, 0.0, None)
    dec = IncrementalTokenDecoder(st_engine.tokenizer)
    parser = Inkling2OutputParser(initial_mode=initial_mode)
    in_thinking = False
    content_parts: list[str] = []

    def on_tok(tid: int) -> bool:
        nonlocal in_thinking
        if tid in st_engine.eos_ids:
            return False
        piece = dec.feed(tid)
        if not piece:
            return True
        r_d, c_d = parser.feed(piece)
        if r_d and show_thinking:
            if not in_thinking:
                sys.stdout.write(f"{DIM}[thinking] ")
                in_thinking = True
            sys.stdout.write(r_d)
            sys.stdout.flush()
        if c_d:
            if in_thinking:
                sys.stdout.write(f"{RESET}\n\n")
                in_thinking = False
            sys.stdout.write(c_d)
            sys.stdout.flush()
            content_parts.append(c_d)
        return True

    stats = st_engine.engine.generate_stream(prompt_ids, opts, on_tok)
    rem_piece = dec.flush()
    if rem_piece:
        r_d, c_d = parser.feed(rem_piece)
        if r_d and show_thinking:
            sys.stdout.write(r_d)
        if c_d:
            if in_thinking:
                sys.stdout.write(f"{RESET}\n\n")
                in_thinking = False
            sys.stdout.write(c_d)
            content_parts.append(c_d)
    r_f, c_f = parser.flush()
    if r_f and show_thinking:
        sys.stdout.write(r_f)
    if in_thinking:
        sys.stdout.write(f"{RESET}\n")
    if c_f:
        sys.stdout.write(c_f)
        content_parts.append(c_f)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return "".join(content_parts), stats


def cmd_serve(args) -> int:
    cfg = ServerConfig(
        pack_path=resolve_pack_path(args.pack),
        dflash_path=args.dflash_pack,
        shader_path=str(DEFAULT_SHADER_PATH),
        model_dir=args.model_dir,
        model_alias=args.model_alias,
        max_context=args.max_context,
        kv_format=args.kv_format,
        use_dflash2=not args.no_dflash2,
        use_ngram=not args.no_ngram,
        verify_k=args.verify_k,
        draft_block=args.draft_block,
        reasoning_effort=args.reasoning_effort,
        api_key=args.api_key or "",
        host=args.host,
        port=args.port,
    )
    run_server(cfg)
    return 0


def cmd_run(args) -> int:
    st_engine = _make_state(args)
    print(
        f"{DIM}[cspeed-metal] {st_engine.engine.device_info()} | load={st_engine.load_ms:.0f}ms | "
        f"DFlash2={st_engine.engine.has_dflash2()} N-gram={not args.no_ngram}{RESET}",
        file=sys.stderr,
    )
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})
    _, stats = _stream_turn(
        st_engine,
        messages,
        args.max_tokens,
        args.temperature,
        args.top_p,
        args.reasoning_effort,
        show_thinking=args.show_thinking,
    )
    print(
        f"{CYAN}[stats] {stats.generated_tokens} tok @ {stats.decode_tps:.1f} tok/s | "
        f"prefill={stats.prefill_ms:.0f}ms (cached={stats.cached_prompt_tokens}/{stats.prompt_tokens}) | "
        f"tok/step={stats.mean_tokens_per_step:.2f} (acc={stats.acceptance_rate:.1f}%, ngram_hits={stats.ngram_hits}){RESET}",
        file=sys.stderr,
    )
    return 0


def cmd_chat(args) -> int:
    st_engine = _make_state(args)
    print(
        f"{GREEN}cspeed-metal-native interactive chat{RESET} ({st_engine.engine.device_info()})\n"
        f"{DIM}Pack: {Path(st_engine.cfg.pack_path).name} | DFlash2={st_engine.engine.has_dflash2()} | "
        f"N-gram={not args.no_ngram} | Type /reset to clear KV, /quit to exit.{RESET}\n"
    )
    messages: list[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    while True:
        try:
            user_text = input(f"{CYAN}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/quit", "/exit", "exit"):
            break
        if user_text == "/reset":
            messages = [{"role": "system", "content": args.system}] if args.system else []
            st_engine.engine.reset()
            print(f"{DIM}[KV cache cleared]{RESET}\n")
            continue

        messages.append({"role": "user", "content": user_text})
        sys.stdout.write(f"{GREEN}assistant>{RESET} ")
        sys.stdout.flush()
        reply, stats = _stream_turn(
            st_engine,
            messages,
            args.max_tokens,
            args.temperature,
            args.top_p,
            args.reasoning_effort,
            show_thinking=args.show_thinking,
        )
        messages.append({"role": "assistant", "content": reply})
        print(
            f"{DIM}  [{stats.decode_tps:.1f} tok/s | {stats.generated_tokens} tok | "
            f"prefill={stats.prefill_ms:.0f}ms (cached={stats.cached_prompt_tokens}/{stats.prompt_tokens}) | "
            f"tok/step={stats.mean_tokens_per_step:.2f} acc={stats.acceptance_rate:.0f}% ngram={stats.ngram_hits}]{RESET}\n"
        )
    return 0


def cmd_bench(args) -> int:
    st_engine = _make_state(args)
    print(f"[cspeed-metal bench] {st_engine.engine.device_info()} | load={st_engine.load_ms:.0f} ms")
    prompt = "Write a clean, well-commented C++20 implementation of a thread-safe LRU cache with O(1) get and put using std::list and std::unordered_map."
    prompt_ids, _ = st_engine.build_chat_prompt_ids([{"role": "user", "content": prompt}], "medium")

    # Warmup
    opts_warm = st_engine.make_options(4, 0.0, 1.0, 0, 0.0, None)
    st_engine.engine.generate_stream(prompt_ids, opts_warm)

    # 1. Pure Metal 4 T=1
    opts_t1 = st_engine.make_options(args.max_tokens, 0.0, 1.0, 0, 0.0, None)
    opts_t1.use_dflash2 = False
    opts_t1.use_ngram = False
    opts_t1.reuse_prefix_cache = False
    st1 = st_engine.engine.generate_stream(prompt_ids, opts_t1)
    print(
        f"  T=1 Autoregressive          : {st1.decode_tps:6.1f} tok/s | "
        f"prefill={st1.prefill_tps:5.1f} tok/s | gpu={st1.avg_gpu_ms:5.2f} ms/tok"
    )

    # 2. Hybrid Basalt N-gram + Native DFlash2
    opts_sp = st_engine.make_options(args.max_tokens, 0.0, 1.0, 0, 0.0, None)
    opts_sp.reuse_prefix_cache = False
    st2 = st_engine.engine.generate_stream(prompt_ids, opts_sp)
    print(
        f"  Hybrid N-gram + DFlash2(k={args.verify_k}): {st2.decode_tps:6.1f} tok/s ({st2.decode_tps/max(1e-6, st1.decode_tps):.2f}x) | "
        f"tok/step={st2.mean_tokens_per_step:.2f} (acc={st2.acceptance_rate:.1f}%, ngram={st2.ngram_hits})"
    )

    # 3. Continuous Batching + Paged-KV + Multi-Family Cascade (when --concurrency > 1)
    if args.concurrency > 1:
        sys_p = "You are an Apple Silicon GPU systems architect. Answer concisely with exact technical facts. " * 3
        b_prompts = [
            st_engine.tokenizer.encode(
                st_engine.tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": f"Explain topic #{i}: Metal 4 paged KV."}],
                    tokenize=False, add_generation_prompt=True, reasoning_effort="none"
                ), add_special_tokens=False
            )
            for i in range(args.concurrency)
        ]
        bs = st_engine.engine.generate_batch(b_prompts, args.max_tokens, True)
        print(
            f"  Continuous Batch (C={args.concurrency}): {bs.agg_decode_tps:6.1f} agg tok/s "
            f"({bs.per_user_decode_tps:.1f}/user) | radix_hits={bs.radix_prefix_hits}/{args.concurrency} "
            f"(cached={bs.total_cached_prefix_tokens}/{bs.total_prompt_tokens}) | cascade_fams={bs.cascade_families}"
        )

    # 4. Per-stage GPU profile
    if args.profile:
        print(st_engine.engine.profile_decode_step(prompt_ids[-1]))
    return 0


def cmd_pack(args) -> int:
    script = Path(__file__).resolve().parents[2] / "tools" / (
        "pack_dflash2_m5.py" if args.dflash2 else "pack_inkling2_m5.py"
    )
    cmd = [sys.executable, str(script)]
    if not args.dflash2:
        cmd += ["--expert-bits", str(args.expert_bits), "--attn-bits", str(args.attn_bits)]
        if args.out:
            cmd += ["--out", args.out]
    elif args.out:
        cmd += ["--out", args.out]
    return subprocess.call(cmd)


def cmd_info(_args) -> int:
    from cspeed_metal import _cspeed_metal as cm
    rt = cm.MetalRuntime(str(DEFAULT_SHADER_PATH.parent))
    caps = rt.caps()
    print("cspeed-metal-native (Apple Silicon Pure Metal 4 C++20 Engine)")
    print(f"  GPU          : {caps.name} ({caps.architecture})")
    print(f"  Working Set  : {caps.recommended_working_set_bytes / (1024**3):.2f} GiB")
    print(f"  Max Buffer   : {caps.max_buffer_length / (1024**3):.2f} GiB")
    print(f"  Metal 4      : {caps.supports_metal4} | MPP Neural Accel: {caps.supports_mpp_matmul}")
    for label, p in (
        ("q4e3-v2 pack", DEFAULT_PACK_Q4E3_V2),
        ("q4e3-v1 pack", DEFAULT_PACK_Q4E3),
        ("q4e2 pack   ", DEFAULT_PACK_Q4E2),
        ("dflash2 pack", DEFAULT_DFLASH_PACK),
    ):
        status = f"{p.stat().st_size / (1024**3):.2f} GiB" if p.exists() else "not packed"
        print(f"  {label} : {p} ({status})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cspeed-metal",
        description="Pure Metal 4 C++20 Inkling-2-Mini + DFlash2 + N-gram Inference Engine",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Start OpenAI-compatible HTTP API server")
    _add_engine_args(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--model-alias", default="inkling2-mini")
    p_serve.add_argument("--reasoning-effort", default="medium", choices=["none", "minimal", "low", "medium", "high"])
    p_serve.add_argument("--api-key", default="")
    p_serve.set_defaults(func=cmd_serve)

    p_run = sub.add_parser("run", help="One-shot streaming prompt generation")
    _add_engine_args(p_run)
    p_run.add_argument("prompt", help="Prompt text")
    p_run.add_argument("--system", default="")
    p_run.add_argument("--max-tokens", type=int, default=256)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--top-p", type=float, default=1.0)
    p_run.add_argument("--reasoning-effort", default="medium", choices=["none", "minimal", "low", "medium", "high"])
    p_run.add_argument("--show-thinking", action="store_true", help="Print reasoning trace before final text")
    p_run.set_defaults(func=cmd_run)

    p_chat = sub.add_parser("chat", help="Interactive streaming multi-turn terminal chat")
    _add_engine_args(p_chat)
    p_chat.add_argument("--system", default="")
    p_chat.add_argument("--max-tokens", type=int, default=512)
    p_chat.add_argument("--temperature", type=float, default=0.0)
    p_chat.add_argument("--top-p", type=float, default=1.0)
    p_chat.add_argument("--reasoning-effort", default="medium", choices=["none", "minimal", "low", "medium", "high"])
    p_chat.add_argument("--show-thinking", action="store_true")
    p_chat.set_defaults(func=cmd_chat)

    p_bench = sub.add_parser("bench", help="Benchmark T=1 vs Hybrid N-gram + Native DFlash2")
    _add_engine_args(p_bench)
    p_bench.add_argument("--max-tokens", type=int, default=128)
    p_bench.add_argument("--concurrency", type=int, default=1, help="Also run C-user continuous batching benchmark (1..16)")
    p_bench.add_argument("--profile", action="store_true", help="Also run per-stage Metal GPU profiler")
    p_bench.set_defaults(func=cmd_bench)

    p_pack = sub.add_parser("pack", help="Pack MLX Inkling-2-Mini or DFlash2 to .cspeed format")
    p_pack.add_argument("--dflash2", action="store_true")
    p_pack.add_argument("--expert-bits", type=int, default=3, choices=[2, 3, 4])
    p_pack.add_argument("--attn-bits", type=int, default=4, choices=[4, 8])
    p_pack.add_argument("--out", default="")
    p_pack.set_defaults(func=cmd_pack)

    p_info = sub.add_parser("info", help="Show Apple Silicon Metal 4 GPU and pack info")
    p_info.set_defaults(func=cmd_info)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
