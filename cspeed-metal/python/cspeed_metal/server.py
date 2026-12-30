"""OpenAI-Compatible HTTP API Server for cspeed-metal-native (Pure Metal 4 C++20).

Exposes:
  - GET  /health
  - GET  /metrics
  - GET  /v1/models
  - POST /v1/chat/completions  (streaming SSE + non-streaming, reasoning_content split, prefix cache hits)
  - POST /v1/completions       (streaming SSE + non-streaming)
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoTokenizer

from cspeed_metal import _cspeed_metal as cm

ROOT_DIR = Path("/Users/arindamsarkarcogitx/Desktop/local_model_exps")
DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "Inkling-2-Mini-MLX-3bit"
DEFAULT_PACK_Q4E3 = ROOT_DIR / "models" / "inkling2-mini-m5-q4e3.cspeed"
DEFAULT_PACK_Q4E3_V2 = ROOT_DIR / "models" / "inkling2-mini-m5-q4e3-v2.cspeed"
DEFAULT_PACK_Q4E2 = ROOT_DIR / "models" / "inkling2-mini-m5-q4e2.cspeed"
DEFAULT_DFLASH_PACK = ROOT_DIR / "models" / "inkling2-dflash2-m5-q4.cspeed"
DEFAULT_SHADER_PATH = ROOT_DIR / "cspeed-metal" / "shaders" / "inkling2_native.metal"

# Inkling-2-Mini special control tags (from tokenizer_config.json)
TAG_MODEL = "<|message_model|>"
TAG_THINKING = "<|content_thinking|>"
TAG_TEXT = "<|content_text|>"
TAG_END = "<|end_message|>"
TAG_EOS = "<|content_model_end_sampling|>"
TAG_INVOKE_JSON = "<|content_invoke_tool_json|>"
TAG_INVOKE_TEXT = "<|content_invoke_tool_text|>"
TAG_TOOL_ERROR = "<|content_tool_error|>"
_PARSER_TAGS = (TAG_MODEL, TAG_THINKING, TAG_TEXT, TAG_END, TAG_EOS, TAG_INVOKE_JSON, TAG_INVOKE_TEXT, TAG_TOOL_ERROR)


def resolve_pack_path(pack_arg: str | None) -> str:
    if not pack_arg or pack_arg == "q4e3":
        return str(DEFAULT_PACK_Q4E3_V2 if DEFAULT_PACK_Q4E3_V2.exists() else DEFAULT_PACK_Q4E3)
    if pack_arg == "q4e3-v1":
        return str(DEFAULT_PACK_Q4E3)
    if pack_arg == "q4e3-v2":
        return str(DEFAULT_PACK_Q4E3_V2)
    if pack_arg == "q4e2":
        return str(DEFAULT_PACK_Q4E2)
    return str(Path(pack_arg).expanduser().resolve())


def _normalize_tool_call(tc: dict[str, Any]) -> dict[str, Any]:
    """OpenAI tool call -> the template's form (arguments as a parsed object)."""
    fn = dict(tc.get("function") or {})
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            args = {"_raw": args}
    if not isinstance(args, dict):
        args = {"value": args} if args is not None else {}
    return {
        "id": tc.get("id"),
        "type": tc.get("type") or "function",
        "function": {"name": str(fn.get("name", "")), "arguments": args},
    }


class IncrementalTokenDecoder:
    """UTF-8-safe incremental BPE token stream decoder (prevents U+FFFD mojibake on multi-byte chars)."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.token_ids: list[int] = []
        self.printed_text: str = ""

    def feed(self, tid: int) -> str:
        self.token_ids.append(int(tid))
        full = self.tokenizer.decode(self.token_ids, skip_special_tokens=False)
        # Hold back incomplete trailing multi-byte UTF-8 sequence (U+FFFD) until next byte token arrives
        if full.endswith("\ufffd"):
            return ""
        if full.startswith(self.printed_text):
            delta = full[len(self.printed_text) :]
            self.printed_text = full
            return delta
        # Fallback if BPE normalization adjusted a boundary
        delta = self.tokenizer.decode([tid], skip_special_tokens=False)
        self.printed_text = full
        return delta

    def flush(self) -> str:
        full = self.tokenizer.decode(self.token_ids, skip_special_tokens=False)
        if full.startswith(self.printed_text):
            rem = full[len(self.printed_text) :]
            self.printed_text = full
            return rem
        return ""


class Inkling2OutputParser:
    """Incremental parser splitting Inkling-2-Mini output into (reasoning_content, content) and tool calls.

    Follows the tokenizer's response_template:
      <|message_model|>[name]<|content_thinking|> ... <|end_message|>         -> reasoning_content
      <|message_model|>[name]<|content_text|> ... <|end_message|>             -> content
        (also <|content_tool_error|>, <|content_invoke_tool_text|>)
      <|message_model|>name<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|> -> tool_calls
    Completed tool calls accumulate in `tool_calls`; `take_tool_calls()` returns the ones not taken yet.
    """

    def __init__(self, initial_mode: str = "init"):
        self.mode = initial_mode  # "init" | "header" | "thinking" | "text" | "tool"
        self._buf = ""
        self._header = ""
        self._tool_buf = ""
        self.tool_calls: list[dict[str, Any]] = []
        self._taken = 0

    def take_tool_calls(self) -> list[dict[str, Any]]:
        new = self.tool_calls[self._taken :]
        self._taken = len(self.tool_calls)
        return new

    def _finish_tool_call(self) -> None:
        raw = self._tool_buf.strip()
        self._tool_buf = ""
        name = self._header.strip()
        arguments: str = "{}"
        try:
            payload = json.loads(raw) if raw else {}
            if isinstance(payload, dict):
                name = str(payload.get("name") or name)
                args = payload.get("args", payload.get("arguments", {}))
                if isinstance(args, str):
                    arguments = args
                else:
                    arguments = json.dumps(args if args is not None else {}, ensure_ascii=False)
            else:
                arguments = raw
        except json.JSONDecodeError:
            arguments = raw  # passed through; the client reports the bad arguments to the model
        self.tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )

    def _emit(self, text: str, reasoning_out: list[str], content_out: list[str]) -> None:
        if not text:
            return
        if self.mode == "header":
            self._header += text
        elif self.mode == "tool":
            self._tool_buf += text
        elif self.mode == "thinking":
            reasoning_out.append(text)
        else:
            if self.mode == "init":
                self.mode = "text"
            content_out.append(text)

    def feed(self, piece: str) -> tuple[str, str]:
        """Returns (reasoning_delta, content_delta)."""
        self._buf += piece
        reasoning_out: list[str] = []
        content_out: list[str] = []

        while self._buf:
            # Earliest complete tag in the buffer.
            idx, tag = -1, ""
            for t in _PARSER_TAGS:
                i = self._buf.find(t)
                if i != -1 and (idx == -1 or i < idx):
                    idx, tag = i, t
            if idx == -1:
                # Hold back a trailing partial `<|...` tag until the next token arrives.
                lt = self._buf.rfind("<|")
                if lt != -1 and "|>" not in self._buf[lt:]:
                    emit, self._buf = self._buf[:lt], self._buf[lt:]
                else:
                    emit, self._buf = self._buf, ""
                self._emit(emit, reasoning_out, content_out)
                break

            self._emit(self._buf[:idx], reasoning_out, content_out)
            self._buf = self._buf[idx + len(tag) :]
            if tag == TAG_MODEL:
                if self.mode == "tool":
                    self._finish_tool_call()
                self.mode = "header"
                self._header = ""
            elif tag == TAG_THINKING:
                self.mode = "thinking"
            elif tag in (TAG_TEXT, TAG_TOOL_ERROR, TAG_INVOKE_TEXT):
                self.mode = "text"
            elif tag == TAG_INVOKE_JSON:
                self.mode = "tool"
                self._tool_buf = ""
            elif tag == TAG_END:
                if self.mode == "tool":
                    self._finish_tool_call()
                    self.mode = "init"
                elif self.mode == "header":
                    self.mode = "init"
            # TAG_EOS: dropped.

        return "".join(reasoning_out), "".join(content_out)

    def flush(self) -> tuple[str, str]:
        reasoning_out: list[str] = []
        content_out: list[str] = []
        rem = self._buf
        self._buf = ""
        for tag in _PARSER_TAGS:
            rem = rem.replace(tag, "")
        self._emit(rem, reasoning_out, content_out)
        if self.mode == "tool" and self._tool_buf.strip():
            self._finish_tool_call()
            self.mode = "init"
        return "".join(reasoning_out), "".join(content_out)


@dataclass
class ServerConfig:
    pack_path: str = str(DEFAULT_PACK_Q4E3_V2 if DEFAULT_PACK_Q4E3_V2.exists() else DEFAULT_PACK_Q4E3)
    dflash_path: str | None = str(DEFAULT_DFLASH_PACK)
    shader_path: str = str(DEFAULT_SHADER_PATH)
    model_dir: str = str(DEFAULT_MODEL_DIR)
    model_alias: str = "inkling2-mini"
    max_context: int = 16384
    kv_format: str = "nvfp4"  # nvfp4 (fastest winner: 60.5 avg / 66.2 peak tok/s) | int8 | fp16
    use_dflash2: bool = True
    use_ngram: bool = True
    verify_k: int = 4
    draft_block: int = 8
    reasoning_effort: str = "medium"
    api_key: str = ""
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class ServerMetrics:
    requests_total: int = 0
    prompt_tokens_total: int = 0
    cached_prompt_tokens_total: int = 0
    generated_tokens_total: int = 0
    decode_ms_total: float = 0.0
    prefill_ms_total: float = 0.0
    total_drafted: int = 0
    total_accepted: int = 0
    ngram_hits_total: int = 0
    started_at: float = field(default_factory=time.time)


class EngineState:
    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.metrics = ServerMetrics()
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_dir, trust_remote_code=True)
        kv_fmt_map = {"fp16": 0, "int8": 1, "nvfp4": 2}
        kv_fmt_id = kv_fmt_map.get((cfg.kv_format or "fp16").lower(), 0)
        self.engine = cm.Inkling2NativeEngine(
            cfg.pack_path, cfg.shader_path, cfg.max_context, 64, kv_fmt_id
        )
        if cfg.use_dflash2 and cfg.dflash_path and Path(cfg.dflash_path).exists():
            self.engine.load_dflash2(cfg.dflash_path)
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        self.eos_ids = self._resolve_stop_ids()

    def _resolve_stop_ids(self) -> list[int]:
        ids: set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            if isinstance(self.tokenizer.eos_token_id, int):
                ids.add(self.tokenizer.eos_token_id)
            else:
                ids.update(int(x) for x in self.tokenizer.eos_token_id)
        for tok in (TAG_EOS, "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                ids.add(tid)
        return sorted(ids)

    def build_chat_prompt_ids(
        self,
        messages: list[dict[str, Any]],
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[list[int], str]:
        effort = (reasoning_effort or self.cfg.reasoning_effort or "medium").lower()
        norm_msgs = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if content is None:
                content = ""
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            entry: dict[str, Any] = {"role": role, "content": str(content)}
            rc = m.get("reasoning_content")
            if role == "assistant" and rc:
                entry["reasoning_content"] = str(rc)
            if role == "assistant" and m.get("tool_calls"):
                entry["tool_calls"] = [_normalize_tool_call(tc) for tc in m["tool_calls"]]
            if role == "tool":
                if m.get("tool_call_id"):
                    entry["tool_call_id"] = str(m["tool_call_id"])
                if m.get("name"):
                    entry["name"] = str(m["name"])
            norm_msgs.append(entry)

        prompt_str = self.tokenizer.apply_chat_template(
            norm_msgs,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
        initial_mode = "init"
        # With tools the model chooses between text and a tool call, so the
        # no-thinking text prefix is only forced when there are no tools.
        if effort == "none" and not tools:
            # Exact Inkling-2 no-thinking assistant turn prefix (matches chat_template history byte-for-byte!)
            prompt_str += f"{TAG_MODEL}{TAG_TEXT}"
            initial_mode = "text"
        ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        return ids, initial_mode

    def make_options(
        self,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        seed: int | None,
        extra_stop_ids: list[int] | None = None,
    ) -> cm.GenerateOptions:
        opts = cm.GenerateOptions()
        opts.max_new_tokens = max(1, int(max_tokens))
        opts.temperature = float(temperature)
        opts.top_p = float(top_p)
        opts.top_k = max(0, int(top_k))
        opts.min_p = float(min_p)
        opts.seed = int(seed) if seed is not None else 0
        opts.stop_on_eos = True
        stops = set(self.eos_ids)
        if extra_stop_ids:
            stops.update(extra_stop_ids)
        opts.stop_tokens = sorted(stops)
        opts.use_dflash2 = bool(self.cfg.use_dflash2 and self.engine.has_dflash2())
        opts.use_ngram = bool(self.cfg.use_ngram)
        opts.verify_k = int(self.cfg.verify_k)
        opts.draft_block = int(self.cfg.draft_block)
        opts.reuse_prefix_cache = True
        return opts

    def record_stats(self, st: cm.NativeBenchStats) -> None:
        m = self.metrics
        m.requests_total += 1
        m.prompt_tokens_total += int(st.prompt_tokens)
        m.cached_prompt_tokens_total += int(st.cached_prompt_tokens)
        m.generated_tokens_total += int(st.generated_tokens)
        m.decode_ms_total += float(st.decode_ms)
        m.prefill_ms_total += float(st.prefill_ms)
        m.total_drafted += int(st.total_drafted)
        m.total_accepted += int(st.total_accepted)
        m.ngram_hits_total += int(st.ngram_hits)


# ---------------------------------------------------------------------------
# OpenAI Request Schemas
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "cogitx-slm-moe"
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "cogitx-slm-moe"
    prompt: str | list[str]
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False


def _normalize_stops(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if s]


def create_app(cfg: ServerConfig) -> FastAPI:
    state = EngineState(cfg)
    app = FastAPI(title="cspeed-metal-native OpenAI API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.engine_state = state

    def verify_auth(authorization: str | None = Header(default=None)):
        if not cfg.api_key:
            return
        expected = f"Bearer {cfg.api_key}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key")

    @app.get("/health")
    def health():
        kv_names = {0: "fp16", 1: "int8", 2: "nvfp4"}
        return {
            "status": "ok",
            "engine": "cspeed-metal-native",
            "model": cfg.model_alias,
            "pack": Path(cfg.pack_path).name,
            "device": state.engine.device_info(),
            "dflash2_loaded": state.engine.has_dflash2(),
            "ngram_enabled": cfg.use_ngram,
            "kv_format": kv_names.get(state.engine.full_kv_format(), cfg.kv_format),
            "kv_cache_mib": round(state.engine.kv_cache_bytes() / (1024**2), 1),
            "max_context": state.engine.max_seq_len(),
            "load_ms": round(state.load_ms, 1),
        }

    @app.get("/metrics")
    def metrics():
        m = state.metrics
        avg_tps = (
            (m.generated_tokens_total / (m.decode_ms_total / 1000.0))
            if m.decode_ms_total > 0
            else 0.0
        )
        acc = (100.0 * m.total_accepted / m.total_drafted) if m.total_drafted > 0 else 0.0
        cache_hit = (
            (100.0 * m.cached_prompt_tokens_total / m.prompt_tokens_total)
            if m.prompt_tokens_total > 0
            else 0.0
        )
        return {
            "uptime_s": round(time.time() - m.started_at, 1),
            "requests_total": m.requests_total,
            "prompt_tokens_total": m.prompt_tokens_total,
            "cached_prompt_tokens_total": m.cached_prompt_tokens_total,
            "prefix_cache_hit_pct": round(cache_hit, 2),
            "generated_tokens_total": m.generated_tokens_total,
            "avg_decode_tps": round(avg_tps, 2),
            "spec_acceptance_pct": round(acc, 2),
            "ngram_hits_total": m.ngram_hits_total,
        }

    @app.get("/v1/models", dependencies=[Depends(verify_auth)])
    def list_models():
        now = int(time.time())
        model_ids = list(dict.fromkeys([
            cfg.model_alias,
            "inkling2-mini",
            "cogitx-slm-moe",
            "inkling2-mini-metal",
            Path(cfg.pack_path).stem,
        ]))
        return {
            "object": "list",
            "data": [
                {
                    "id": mid,
                    "object": "model",
                    "created": now,
                    "owned_by": "cspeed-metal-native",
                }
                for mid in model_ids
            ],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(verify_auth)])
    async def chat_completions(req: ChatCompletionRequest, raw_request: Request):
        max_toks = req.max_completion_tokens or req.max_tokens or 2048
        stop_strs = _normalize_stops(req.stop)
        tools = req.tools if req.tools and req.tool_choice != "none" else None
        prompt_ids, initial_mode = state.build_chat_prompt_ids(
            [m.model_dump() for m in req.messages], req.reasoning_effort, tools
        )
        if len(prompt_ids) >= state.engine.max_seq_len():
            raise HTTPException(
                status_code=400,
                detail=f"Prompt length ({len(prompt_ids)}) exceeds max_context ({state.engine.max_seq_len()})",
            )
        opts = state.make_options(
            max_toks, req.temperature, req.top_p, req.top_k, req.min_p, req.seed
        )
        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_name = req.model or cfg.model_alias

        if not req.stream:
            def _run_sync():
                with state.lock:
                    dec = IncrementalTokenDecoder(state.tokenizer)
                    parser = Inkling2OutputParser(initial_mode=initial_mode)
                    all_reasoning: list[str] = []
                    all_content: list[str] = []
                    finish_reason = "stop"
                    hit_stop_str = False

                    def on_tok(tid: int) -> bool:
                        nonlocal hit_stop_str
                        if tid in state.eos_ids:
                            return False
                        piece = dec.feed(tid)
                        if not piece:
                            return True
                        r_d, c_d = parser.feed(piece)
                        if r_d:
                            all_reasoning.append(r_d)
                        if c_d:
                            all_content.append(c_d)
                            if stop_strs:
                                joined = "".join(all_content)
                                for s in stop_strs:
                                    if s in joined:
                                        hit_stop_str = True
                                        return False
                        return True

                    st = state.engine.generate_stream(prompt_ids, opts, on_tok)
                    state.record_stats(st)
                    rem_piece = dec.flush()
                    if rem_piece:
                        r_d, c_d = parser.feed(rem_piece)
                        if r_d:
                            all_reasoning.append(r_d)
                        if c_d:
                            all_content.append(c_d)
                    r_f, c_f = parser.flush()
                    if r_f:
                        all_reasoning.append(r_f)
                    if c_f:
                        all_content.append(c_f)
                    content_str = "".join(all_content)
                    if hit_stop_str:
                        for s in stop_strs:
                            if s in content_str:
                                content_str = content_str.split(s)[0]
                    elif st.generated_tokens >= opts.max_new_tokens and (
                        not st.output_tokens or st.output_tokens[-1] not in state.eos_ids
                    ):
                        finish_reason = "length"
                    reasoning_str = "".join(all_reasoning)
                    if parser.tool_calls and finish_reason == "stop":
                        finish_reason = "tool_calls"
                    return st, reasoning_str, content_str, finish_reason, parser.tool_calls

            st, reasoning_str, content_str, finish_reason, tool_calls = await asyncio.to_thread(_run_sync)
            msg: dict[str, Any] = {"role": "assistant", "content": content_str}
            if reasoning_str:
                msg["reasoning_content"] = reasoning_str
            if tool_calls:
                msg["tool_calls"] = tool_calls
                if not content_str:
                    msg["content"] = None
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": int(st.prompt_tokens),
                        "completion_tokens": int(st.generated_tokens),
                        "total_tokens": int(st.prompt_tokens + st.generated_tokens),
                        "prompt_tokens_details": {
                            "cached_tokens": int(st.cached_prompt_tokens)
                        },
                    },
                    "timings": {
                        "prefill_ms": round(st.prefill_ms, 2),
                        "decode_ms": round(st.decode_ms, 2),
                        "decode_tps": round(st.decode_tps, 2),
                        "mean_tokens_per_step": round(st.mean_tokens_per_step, 2),
                        "acceptance_rate": round(st.acceptance_rate, 1),
                        "ngram_hits": int(st.ngram_hits),
                    },
                }
            )

        # Streaming SSE path (UTF-8-safe incremental decoder + stop-string holdback)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        cancel_ev = threading.Event()
        include_usage = bool((req.stream_options or {}).get("include_usage", False))
        holdback = max((len(s) - 1 for s in stop_strs), default=0)

        def _producer():
            with state.lock:
                dec = IncrementalTokenDecoder(state.tokenizer)
                parser = Inkling2OutputParser(initial_mode=initial_mode)
                pending_content = ""
                hit_stop_str = False
                finish_reason = "stop"
                try:
                    def _emit_content(c_d: str, final: bool = False) -> bool:
                        nonlocal pending_content, hit_stop_str
                        pending_content += c_d
                        if stop_strs:
                            earliest = -1
                            for s in stop_strs:
                                idx = pending_content.find(s)
                                if idx != -1 and (earliest == -1 or idx < earliest):
                                    earliest = idx
                            if earliest != -1:
                                out_part = pending_content[:earliest]
                                pending_content = ""
                                hit_stop_str = True
                                if out_part:
                                    loop.call_soon_threadsafe(q.put_nowait, ("delta", ("", out_part)))
                                return False
                            if not final and len(pending_content) > holdback:
                                emit_n = len(pending_content) - holdback
                                out_part = pending_content[:emit_n]
                                pending_content = pending_content[emit_n:]
                                loop.call_soon_threadsafe(q.put_nowait, ("delta", ("", out_part)))
                            elif final and pending_content:
                                out_part = pending_content
                                pending_content = ""
                                loop.call_soon_threadsafe(q.put_nowait, ("delta", ("", out_part)))
                            return True
                        if pending_content:
                            out_part = pending_content
                            pending_content = ""
                            loop.call_soon_threadsafe(q.put_nowait, ("delta", ("", out_part)))
                        return True

                    def on_tok(tid: int) -> bool:
                        if cancel_ev.is_set() or tid in state.eos_ids:
                            return False
                        piece = dec.feed(tid)
                        if not piece:
                            return True
                        r_d, c_d = parser.feed(piece)
                        if r_d:
                            loop.call_soon_threadsafe(q.put_nowait, ("delta", (r_d, "")))
                        if c_d:
                            if not _emit_content(c_d, final=False):
                                return False
                        for call in parser.take_tool_calls():
                            loop.call_soon_threadsafe(q.put_nowait, ("tool_call", call))
                        return True

                    st = state.engine.generate_stream(prompt_ids, opts, on_tok)
                    state.record_stats(st)
                    rem_piece = dec.flush()
                    if rem_piece and not hit_stop_str:
                        r_d, c_d = parser.feed(rem_piece)
                        if r_d:
                            loop.call_soon_threadsafe(q.put_nowait, ("delta", (r_d, "")))
                        if c_d:
                            _emit_content(c_d, final=False)
                    r_f, c_f = parser.flush()
                    if r_f and not hit_stop_str:
                        loop.call_soon_threadsafe(q.put_nowait, ("delta", (r_f, "")))
                    if not hit_stop_str:
                        _emit_content(c_f, final=True)
                    for call in parser.take_tool_calls():
                        loop.call_soon_threadsafe(q.put_nowait, ("tool_call", call))
                    if not hit_stop_str and st.generated_tokens >= opts.max_new_tokens and (
                        not st.output_tokens or st.output_tokens[-1] not in state.eos_ids
                    ):
                        finish_reason = "length"
                    loop.call_soon_threadsafe(q.put_nowait, ("done", (st, finish_reason)))
                except Exception as exc:
                    loop.call_soon_threadsafe(q.put_nowait, ("error", str(exc)))

        threading.Thread(target=_producer, daemon=True).start()

        async def _sse_gen() -> AsyncIterator[str]:
            # First chunk announcing assistant role
            first_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first_chunk)}\n\n"
            tool_call_count = 0

            while True:
                if await raw_request.is_disconnected():
                    cancel_ev.set()
                    break
                kind, payload = await q.get()
                if kind == "delta":
                    r_d, c_d = payload
                    delta: dict[str, Any] = {}
                    if r_d:
                        delta["reasoning_content"] = r_d
                    if c_d:
                        delta["content"] = c_d
                    if delta:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                elif kind == "tool_call":
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"tool_calls": [dict(payload, index=tool_call_count)]},
                                "finish_reason": None,
                            }
                        ],
                    }
                    tool_call_count += 1
                    yield f"data: {json.dumps(chunk)}\n\n"
                elif kind == "done":
                    st, finish_reason = payload
                    if tool_call_count and finish_reason == "stop":
                        finish_reason = "tool_calls"
                    final_chunk: dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    if include_usage:
                        final_chunk["usage"] = {
                            "prompt_tokens": int(st.prompt_tokens),
                            "completion_tokens": int(st.generated_tokens),
                            "total_tokens": int(st.prompt_tokens + st.generated_tokens),
                            "prompt_tokens_details": {
                                "cached_tokens": int(st.cached_prompt_tokens)
                            },
                        }
                        final_chunk["timings"] = {
                            "prefill_ms": round(st.prefill_ms, 2),
                            "decode_ms": round(st.decode_ms, 2),
                            "decode_tps": round(st.decode_tps, 2),
                            "mean_tokens_per_step": round(st.mean_tokens_per_step, 2),
                            "acceptance_rate": round(st.acceptance_rate, 1),
                            "ngram_hits": int(st.ngram_hits),
                        }
                    yield f"data: {json.dumps(final_chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                    break
                elif kind == "error":
                    yield f"data: {json.dumps({'error': {'message': payload}})}\n\n"
                    yield "data: [DONE]\n\n"
                    break

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/completions", dependencies=[Depends(verify_auth)])
    async def completions(req: CompletionRequest, raw_request: Request):
        prompt_str = req.prompt[0] if isinstance(req.prompt, list) else req.prompt
        prompt_ids = state.tokenizer.encode(prompt_str, add_special_tokens=True)
        stop_strs = _normalize_stops(req.stop)
        opts = state.make_options(
            req.max_tokens, req.temperature, req.top_p, req.top_k, req.min_p, req.seed
        )
        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_name = req.model or cfg.model_alias

        if not req.stream:
            def _run_sync():
                with state.lock:
                    pieces: list[str] = []

                    def on_tok(tid: int) -> bool:
                        if tid in state.eos_ids:
                            return False
                        pieces.append(state.tokenizer.decode([tid], skip_special_tokens=False))
                        if stop_strs:
                            j = "".join(pieces)
                            for s in stop_strs:
                                if s in j:
                                    return False
                        return True

                    st = state.engine.generate_stream(prompt_ids, opts, on_tok)
                    state.record_stats(st)
                    text = "".join(pieces)
                    for s in stop_strs:
                        if s in text:
                            text = text.split(s)[0]
                    return st, text

            st, text = await asyncio.to_thread(_run_sync)
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": int(st.prompt_tokens),
                        "completion_tokens": int(st.generated_tokens),
                        "total_tokens": int(st.prompt_tokens + st.generated_tokens),
                    },
                    "timings": {
                        "decode_tps": round(st.decode_tps, 2),
                        "prefill_ms": round(st.prefill_ms, 2),
                    },
                }
            )

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        cancel_ev = threading.Event()

        def _producer():
            with state.lock:
                dec = IncrementalTokenDecoder(state.tokenizer)

                def on_tok(tid: int) -> bool:
                    if cancel_ev.is_set() or tid in state.eos_ids:
                        return False
                    piece = dec.feed(tid)
                    if piece:
                        loop.call_soon_threadsafe(q.put_nowait, ("delta", piece))
                    return True

                st = state.engine.generate_stream(prompt_ids, opts, on_tok)
                state.record_stats(st)
                rem = dec.flush()
                if rem:
                    loop.call_soon_threadsafe(q.put_nowait, ("delta", rem))
                loop.call_soon_threadsafe(q.put_nowait, ("done", st))

        threading.Thread(target=_producer, daemon=True).start()

        async def _sse():
            while True:
                if await raw_request.is_disconnected():
                    cancel_ev.set()
                    break
                kind, payload = await q.get()
                if kind == "delta":
                    chunk = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": payload, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                else:
                    chunk = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                    break

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app


def run_server(cfg: ServerConfig) -> None:
    app = create_app(cfg)
    st = app.state.engine_state
    kv_names = {0: "fp16", 1: "int8", 2: "nvfp4"}
    print(
        f"[cspeed-metal] Pure Metal 4 C++20 Server ready in {st.load_ms:.0f} ms!\n"
        f"  Device : {st.engine.device_info()}\n"
        f"  Model  : {cfg.model_alias} ({Path(cfg.pack_path).name})\n"
        f"  KV     : {kv_names.get(st.engine.full_kv_format(), cfg.kv_format)} ({st.engine.kv_cache_bytes() / (1024**2):.0f} MiB, max_ctx={st.engine.max_seq_len()})\n"
        f"  Spec   : DFlash2={st.engine.has_dflash2()} (k={cfg.verify_k}, blk={cfg.draft_block}) | N-gram={cfg.use_ngram}\n"
        f"  URL    : http://{cfg.host}:{cfg.port}/v1/chat/completions",
        flush=True,
    )
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")


def config_from_env() -> ServerConfig:
    return ServerConfig(
        pack_path=resolve_pack_path(os.environ.get("PACK", os.environ.get("MODEL_PATH", "q4e3-v2"))),
        dflash_path=os.environ.get("DFLASH_PATH", str(DEFAULT_DFLASH_PACK)),
        shader_path=os.environ.get("SHADER_PATH", str(DEFAULT_SHADER_PATH)),
        model_dir=os.environ.get("MODEL_DIR", str(DEFAULT_MODEL_DIR)),
        model_alias=os.environ.get("MODEL_ALIAS", "inkling2-mini"),
        max_context=int(os.environ.get("MAX_CONTEXT", "16384")),
        kv_format=os.environ.get("KV_FORMAT", "nvfp4"),
        use_dflash2=os.environ.get("DFLASH2", "true").lower() not in ("0", "false", "no"),
        use_ngram=os.environ.get("NGRAM", "true").lower() not in ("0", "false", "no"),
        verify_k=int(os.environ.get("VERIFY_K", "4")),
        draft_block=int(os.environ.get("DRAFT_BLOCK", "8")),
        reasoning_effort=os.environ.get("REASONING_EFFORT", "medium"),
        api_key=os.environ.get("API_KEY", ""),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    run_server(config_from_env())
