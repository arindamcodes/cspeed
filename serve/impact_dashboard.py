#!/usr/bin/env python3
"""CogitX-Speed Serving — Impact & Token Savings Dashboard.

Polls the local Basalt inference server (/metrics) every second for live token,
cache, latency, and throughput telemetry, and automatically syncs latest frontier
model pricing (OpenAI GPT, Anthropic Claude Opus, Google Gemini) from OpenRouter's
public /api/v1/models endpoint plus live USD/INR exchange rates.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
FX_USD_URL = "https://open.er-api.com/v6/latest/USD"

# Fallback defaults used only before the first OpenRouter sync succeeds.
DEFAULT_MODELS = [
    {
        "key": "gpt",
        "family": "openai",
        "name": "GPT-6.3 Astra",
        "subtitle": "OpenAI Frontier Flagship",
        "source_id": "openai/gpt-6.3-astra",
        "input_per_m": 8.0,
        "cached_per_m": 0.40,
        "cache_write_mult": 1.0,
        "output_per_m": 40.0,
        "color": "#18181b",
        "custom": False,
    },
    {
        "key": "opus",
        "family": "anthropic",
        "name": "Claude Opus 5.6",
        "subtitle": "Anthropic Frontier Reasoning",
        "source_id": "anthropic/claude-opus-5.6",
        "input_per_m": 4.0,
        "cached_per_m": 0.20,
        "cache_write_mult": 1.25,
        "output_per_m": 20.0,
        "color": "#1b6e3a",
        "custom": False,
    },
    {
        "key": "gemini",
        "family": "google",
        "name": "Gemini 4 Carbon",
        "subtitle": "Google Frontier Flagship",
        "source_id": "google/gemini-4-carbon",
        "input_per_m": 4.0,
        "cached_per_m": 0.20,
        "cache_write_mult": 1.0,
        "output_per_m": 20.0,
        "color": "#2563eb",
        "custom": False,
    },
    {
        "key": "gemini_std",
        "family": "google_std",
        "name": "Gemini 4 Neon",
        "subtitle": "Google High-Speed Frontier",
        "source_id": "google/gemini-4-neon",
        "input_per_m": 3.0,
        "cached_per_m": 0.15,
        "cache_write_mult": 1.0,
        "output_per_m": 15.0,
        "color": "#475569",
        "custom": False,
    },
]


def _round_rate(val: float) -> float:
    if val <= 0:
        return 0.0
    if val >= 10:
        return round(val, 2)
    if val >= 1:
        return round(val, 3)
    return round(val, 4)


def _extract_pricing(model_obj: dict[str, Any]) -> tuple[float, float, float]:
    pr = model_obj.get("pricing") or {}
    in_m = float(pr.get("prompt") or 0) * 1e6
    out_m = float(pr.get("completion") or 0) * 1e6
    raw_cache = pr.get("input_cache_read")
    if raw_cache is not None and float(raw_cache) > 0:
        cache_m = float(raw_cache) * 1e6
    else:
        cache_m = in_m * 0.10
    return _round_rate(in_m), _round_rate(cache_m), _round_rate(out_m)


def _clean_name(raw: str, prefix: str) -> str:
    name = raw or ""
    if name.startswith(prefix):
        name = name[len(prefix) :].strip()
    return name


def _parse_version_tuple(model_id: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", model_id)
    return tuple(int(n) for n in nums[:3]) if nums else (0,)


def pick_latest_frontier_models(catalog: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Select the newest flagship GPT, Claude Opus, Gemini Frontier, and Gemini Standard models."""
    found: dict[str, dict[str, Any]] = {}

    def valid_base(m: dict[str, Any]) -> bool:
        mid = (m.get("id") or "").lower()
        if ":" in mid:
            return False
        pr = m.get("pricing") or {}
        try:
            in_p = float(pr.get("prompt") or 0)
            out_p = float(pr.get("completion") or 0)
        except (TypeError, ValueError):
            return False
        return in_p > 0 and out_p > 0

    # 1. OpenAI GPT latest general flagship (exclude mini/nano/cyber/audio/realtime/search/image/codex/oss/budget tiers)
    gpt_exclude = (
        "mini",
        "nano",
        "cyber",
        "audio",
        "realtime",
        "search",
        "image",
        "codex",
        "oss",
        "luna",
        "terra",
        "sol",
        "preview",
        "chat",
    )
    gpt_cands = [
        m
        for m in catalog
        if valid_base(m)
        and (m.get("id") or "").lower().startswith("openai/gpt-")
        and not any(tok in (m.get("id") or "").lower() for tok in gpt_exclude)
    ]
    if gpt_cands:
        gpt_cands.sort(
            key=lambda m: (
                _parse_version_tuple(m["id"]),
                int(m.get("created") or 0),
                float((m.get("pricing") or {}).get("completion") or 0),
            ),
            reverse=True,
        )
        m = gpt_cands[0]
        in_m, cache_m, out_m = _extract_pricing(m)
        found["gpt"] = {
            "name": _clean_name(m.get("name") or m["id"], "OpenAI:"),
            "source_id": m["id"],
            "input_per_m": in_m,
            "cached_per_m": cache_m,
            "output_per_m": out_m,
            "context_length": m.get("context_length"),
        }

    # 2. Anthropic Claude Opus latest frontier
    opus_cands = [
        m
        for m in catalog
        if valid_base(m) and (m.get("id") or "").lower().startswith("anthropic/claude-opus-")
    ]
    if opus_cands:
        opus_cands.sort(
            key=lambda m: (
                _parse_version_tuple(m["id"]),
                int(m.get("created") or 0),
            ),
            reverse=True,
        )
        m = opus_cands[0]
        in_m, cache_m, out_m = _extract_pricing(m)
        found["opus"] = {
            "name": _clean_name(m.get("name") or m["id"], "Anthropic:"),
            "source_id": m["id"],
            "input_per_m": in_m,
            "cached_per_m": cache_m,
            "output_per_m": out_m,
            "context_length": m.get("context_length"),
        }

    # 3. Google Gemini latest flagship frontier (exclude flash/lite/nano/hydrogen/image/audio/embedding)
    gem_exclude = ("flash", "lite", "nano", "hydrogen", "image", "audio", "embedding", "exp", "preview")
    gem_cands = [
        m
        for m in catalog
        if valid_base(m)
        and (m.get("id") or "").lower().startswith("google/gemini-")
        and not any(tok in (m.get("id") or "").lower() for tok in gem_exclude)
    ]
    if not gem_cands:
        gem_cands = [
            m
            for m in catalog
            if valid_base(m)
            and (m.get("id") or "").lower().startswith("google/gemini-")
            and "flash" not in (m.get("id") or "").lower()
            and "lite" not in (m.get("id") or "").lower()
        ]
    if gem_cands:
        # Top flagship = highest major version, then highest output price (flagship tier), then newest created.
        gem_cands.sort(
            key=lambda m: (
                _parse_version_tuple(m["id"])[0],
                float((m.get("pricing") or {}).get("completion") or 0),
                int(m.get("created") or 0),
            ),
            reverse=True,
        )
        top = gem_cands[0]
        in_m, cache_m, out_m = _extract_pricing(top)
        found["gemini"] = {
            "name": _clean_name(top.get("name") or top["id"], "Google:"),
            "source_id": top["id"],
            "input_per_m": in_m,
            "cached_per_m": cache_m,
            "output_per_m": out_m,
            "context_length": top.get("context_length"),
        }

        # Secondary Google frontier tier (newest distinct model with lower price than top flagship, e.g. Gemini 4 Neon)
        std_cands = [
            m
            for m in gem_cands[1:]
            if m["id"] != top["id"]
            and float((m.get("pricing") or {}).get("completion") or 0)
            < float((top.get("pricing") or {}).get("completion") or 0)
        ]
        if std_cands:
            std_cands.sort(key=lambda m: (int(m.get("created") or 0), _parse_version_tuple(m["id"])), reverse=True)
            s = std_cands[0]
            s_in, s_cache, s_out = _extract_pricing(s)
            found["gemini_std"] = {
                "name": _clean_name(s.get("name") or s["id"], "Google:"),
                "source_id": s["id"],
                "input_per_m": s_in,
                "cached_per_m": s_cache,
                "output_per_m": s_out,
                "context_length": s.get("context_length"),
            }

    return found


class DashboardState:
    def __init__(self, basalt_url: str, state_path: Path, sync_interval_s: int = 600):
        self.basalt_url = basalt_url.rstrip("/")
        self.state_path = state_path
        self.sync_interval_s = sync_interval_s
        self.lock = threading.Lock()

        self.models: list[dict[str, Any]] = [dict(m) for m in DEFAULT_MODELS]
        self.local_gpu_inr_monthly: float = 94000.0
        self.inr_per_usd: float = 93.63
        # Realistic cloud multi-tenant cache survival vs our dedicated Blackwell VRAM root pinning:
        # Cloud APIs enforce 5-min ephemeral TTLs, multi-tenant shard evictions, and cache-write fees
        # (no dedicated GPU pinning across 8-18 experiences). Default 25% = realistic cloud cache hit share.
        self.cloud_cache_efficiency_pct: float = 25.0
        self.fx_custom: bool = False
        self.fx_updated_at: float = 0.0
        self.pricing_updated_at: float = 0.0
        self.pricing_source: str = "defaults"
        self.pricing_error: str | None = None

        # Cumulative totals persisted across Basalt restarts
        self.all_time_since: float = time.time()
        self.carry_requests: int = 0
        self.carry_prompt: int = 0
        self.carry_reused: int = 0
        self.carry_written: int = 0
        self.last_raw_since: float | None = None
        self.last_raw_requests: int = 0
        self.last_raw_prompt: int = 0
        self.last_raw_reused: int = 0
        self.last_raw_written: int = 0

        # Optional "Start From 0" baseline snapshot
        self.baseline: dict[str, Any] | None = None

        # Cached latest Basalt snapshot
        self.latest_basalt: dict[str, Any] = {}
        self.basalt_ok: bool = False
        self.basalt_error: str | None = None
        self.basalt_updated_at: float = 0.0

        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        saved_models = data.get("models")
        if isinstance(saved_models, list) and len(saved_models) >= 3:
            by_key = {m.get("key"): m for m in saved_models if isinstance(m, dict) and m.get("key")}
            merged = []
            for d in DEFAULT_MODELS:
                m = dict(d)
                if d["key"] in by_key:
                    m.update(by_key[d["key"]])
                merged.append(m)
            self.models = merged
        if isinstance(data.get("local_gpu_inr_monthly"), (int, float)):
            self.local_gpu_inr_monthly = float(data["local_gpu_inr_monthly"])
        if isinstance(data.get("inr_per_usd"), (int, float)) and data["inr_per_usd"] > 0:
            self.inr_per_usd = float(data["inr_per_usd"])
        if isinstance(data.get("cloud_cache_efficiency_pct"), (int, float)):
            self.cloud_cache_efficiency_pct = max(0.0, min(100.0, float(data["cloud_cache_efficiency_pct"])))
        self.fx_custom = bool(data.get("fx_custom", False))
        self.fx_updated_at = float(data.get("fx_updated_at", 0.0))
        self.pricing_updated_at = float(data.get("pricing_updated_at", 0.0))
        self.pricing_source = str(data.get("pricing_source", "defaults"))

        for attr in (
            "all_time_since",
            "carry_requests",
            "carry_prompt",
            "carry_reused",
            "carry_written",
            "last_raw_requests",
            "last_raw_prompt",
            "last_raw_reused",
            "last_raw_written",
        ):
            if isinstance(data.get(attr), (int, float)):
                setattr(self, attr, type(getattr(self, attr))(data[attr]))
        if isinstance(data.get("last_raw_since"), (int, float)):
            self.last_raw_since = float(data["last_raw_since"])
        if isinstance(data.get("baseline"), dict):
            self.baseline = data["baseline"]

    def _save_state_locked(self) -> None:
        payload = {
            "models": self.models,
            "local_gpu_inr_monthly": self.local_gpu_inr_monthly,
            "inr_per_usd": self.inr_per_usd,
            "cloud_cache_efficiency_pct": self.cloud_cache_efficiency_pct,
            "fx_custom": self.fx_custom,
            "fx_updated_at": self.fx_updated_at,
            "pricing_updated_at": self.pricing_updated_at,
            "pricing_source": self.pricing_source,
            "all_time_since": self.all_time_since,
            "carry_requests": self.carry_requests,
            "carry_prompt": self.carry_prompt,
            "carry_reused": self.carry_reused,
            "carry_written": self.carry_written,
            "last_raw_since": self.last_raw_since,
            "last_raw_requests": self.last_raw_requests,
            "last_raw_prompt": self.last_raw_prompt,
            "last_raw_reused": self.last_raw_reused,
            "last_raw_written": self.last_raw_written,
            "baseline": self.baseline,
        }
        tmp = self.state_path.with_suffix(".tmp")
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError:
            pass

    def poll_basalt_once(self) -> None:
        try:
            req = urllib.request.Request(
                f"{self.basalt_url}/metrics",
                headers={"Accept": "application/json", "Cache-Control": "no-cache"},
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            with self.lock:
                self.basalt_ok = False
                self.basalt_error = str(exc)
            return

        totals = data.get("totals") or {}
        raw_since = float(totals.get("since") or time.time())
        raw_req = int(totals.get("requests") or 0)
        raw_prompt = int(totals.get("prompt") or 0)
        raw_reused = int(totals.get("reused") or 0)
        raw_written = int(totals.get("written") or 0)

        with self.lock:
            changed = False
            if self.last_raw_since is None:
                self.last_raw_since = raw_since
                self.all_time_since = min(self.all_time_since, raw_since)
                changed = True
            elif (
                abs(raw_since - self.last_raw_since) > 5.0
                or raw_req < self.last_raw_requests
                or raw_prompt < self.last_raw_prompt
            ):
                # Basalt restarted: fold previous server session counts into carry totals
                self.carry_requests += self.last_raw_requests
                self.carry_prompt += self.last_raw_prompt
                self.carry_reused += self.last_raw_reused
                self.carry_written += self.last_raw_written
                self.last_raw_since = raw_since
                changed = True

            if (
                raw_req != self.last_raw_requests
                or raw_prompt != self.last_raw_prompt
                or raw_reused != self.last_raw_reused
                or raw_written != self.last_raw_written
            ):
                self.last_raw_requests = raw_req
                self.last_raw_prompt = raw_prompt
                self.last_raw_reused = raw_reused
                self.last_raw_written = raw_written
                changed = True

            self.latest_basalt = data
            self.basalt_ok = True
            self.basalt_error = None
            self.basalt_updated_at = time.time()
            if changed:
                self._save_state_locked()

    def sync_live_pricing(self, force_reset_custom: bool = False) -> dict[str, Any]:
        """Fetch live frontier pricing from OpenRouter and USD/INR rate from open.er-api.com."""
        result: dict[str, Any] = {"ok": False, "updated_models": [], "fx_updated": False, "error": None}
        try:
            req = urllib.request.Request(
                OPENROUTER_MODELS_URL,
                headers={"User-Agent": "CogitX-Speed-Impact/1.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                catalog = json.loads(resp.read().decode("utf-8")).get("data") or []
            picked = pick_latest_frontier_models(catalog)
        except Exception as exc:
            with self.lock:
                self.pricing_error = f"OpenRouter sync failed: {exc}"
            result["error"] = str(exc)
            return result

        fx_rate: float | None = None
        try:
            fx_req = urllib.request.Request(
                FX_USD_URL,
                headers={"User-Agent": "CogitX-Speed-Impact/1.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(fx_req, timeout=6.0) as resp:
                fx_json = json.loads(resp.read().decode("utf-8"))
                inr = (fx_json.get("rates") or {}).get("INR")
                if isinstance(inr, (int, float)) and inr > 20:
                    fx_rate = round(float(inr), 2)
        except Exception:
            fx_rate = None

        now = time.time()
        with self.lock:
            for m in self.models:
                key = m["key"]
                if key not in picked:
                    continue
                if m.get("custom") and not force_reset_custom:
                    continue
                live_m = picked[key]
                m["name"] = live_m["name"]
                m["source_id"] = live_m["source_id"]
                m["input_per_m"] = live_m["input_per_m"]
                m["cached_per_m"] = live_m["cached_per_m"]
                m["output_per_m"] = live_m["output_per_m"]
                m["custom"] = False
                result["updated_models"].append(key)

            if fx_rate is not None and (not self.fx_custom or force_reset_custom):
                self.inr_per_usd = fx_rate
                self.fx_custom = False
                self.fx_updated_at = now
                result["fx_updated"] = True

            self.pricing_updated_at = now
            self.pricing_source = "OpenRouter Live API"
            self.pricing_error = None
            self._save_state_locked()

        result["ok"] = True
        return result

    def update_pricing(self, body: dict[str, Any]) -> None:
        with self.lock:
            if isinstance(body.get("local_gpu_inr_monthly"), (int, float)) and body["local_gpu_inr_monthly"] >= 0:
                self.local_gpu_inr_monthly = float(body["local_gpu_inr_monthly"])
            if isinstance(body.get("inr_per_usd"), (int, float)) and body["inr_per_usd"] > 0:
                new_fx = float(body["inr_per_usd"])
                if abs(new_fx - self.inr_per_usd) > 1e-4:
                    self.inr_per_usd = new_fx
                    self.fx_custom = True
            if isinstance(body.get("cloud_cache_efficiency_pct"), (int, float)):
                self.cloud_cache_efficiency_pct = max(0.0, min(100.0, float(body["cloud_cache_efficiency_pct"])))
            incoming = body.get("models")
            if isinstance(incoming, list):
                by_key = {m.get("key"): m for m in incoming if isinstance(m, dict) and m.get("key")}
                for m in self.models:
                    upd = by_key.get(m["key"])
                    if not upd:
                        continue
                    changed = False
                    for fld in ("name",):
                        if isinstance(upd.get(fld), str) and upd[fld].strip() and upd[fld].strip() != m[fld]:
                            m[fld] = upd[fld].strip()
                            changed = True
                    for fld in ("input_per_m", "cached_per_m", "output_per_m"):
                        if isinstance(upd.get(fld), (int, float)) and upd[fld] >= 0:
                            val = _round_rate(float(upd[fld]))
                            if abs(val - float(m[fld])) > 1e-6:
                                m[fld] = val
                                changed = True
                    if changed:
                        m["custom"] = True
            self._save_state_locked()

    def toggle_baseline(self) -> bool:
        with self.lock:
            if self.baseline is not None:
                self.baseline = None
            else:
                self.baseline = {
                    "since": time.time(),
                    "requests": self.carry_requests + self.last_raw_requests,
                    "prompt": self.carry_prompt + self.last_raw_prompt,
                    "reused": self.carry_reused + self.last_raw_reused,
                    "written": self.carry_written + self.last_raw_written,
                }
            self._save_state_locked()
            return self.baseline is not None

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            all_req = self.carry_requests + self.last_raw_requests
            all_prompt = self.carry_prompt + self.last_raw_prompt
            all_reused = min(self.carry_reused + self.last_raw_reused, all_prompt)
            all_written = self.carry_written + self.last_raw_written

            if self.baseline is not None:
                since = float(self.baseline["since"])
                req_cnt = max(0, all_req - int(self.baseline["requests"]))
                prompt_tot = max(0, all_prompt - int(self.baseline["prompt"]))
                reused_tot = min(prompt_tot, max(0, all_reused - int(self.baseline["reused"])))
                written_tot = max(0, all_written - int(self.baseline["written"]))
                baseline_active = True
            else:
                since = self.all_time_since
                req_cnt = all_req
                prompt_tot = all_prompt
                reused_tot = all_reused
                written_tot = all_written
                baseline_active = False

            fresh_tot = max(0, prompt_tot - reused_tot)
            total_tokens = prompt_tot + written_tot
            cache_hit_pct = (reused_tot / prompt_tot * 100.0) if prompt_tot > 0 else 0.0
            elapsed_hours = max((now - since) / 3600.0, 1.0 / 3600.0)

            usd_monthly = self.local_gpu_inr_monthly / max(self.inr_per_usd, 1.0)
            usd_daily = usd_monthly / 30.0
            usd_hourly = usd_monthly / 720.0
            elapsed_usd = usd_hourly * elapsed_hours
            per_m_usd = (elapsed_usd / (total_tokens / 1e6)) if total_tokens > 0 else 0.0

            eff = max(0.0, min(1.0, self.cloud_cache_efficiency_pct / 100.0))
            cloud_cached_toks = int(round(reused_tot * eff))
            cloud_uncached_toks = max(0, prompt_tot - cloud_cached_toks)
            cloud_cache_hit_pct = (cloud_cached_toks / prompt_tot * 100.0) if prompt_tot > 0 else 0.0

            comparisons = []
            for m in self.models:
                in_r = float(m["input_per_m"])
                ca_r = float(m["cached_per_m"])
                cw_mult = float(m.get("cache_write_mult") or 1.0)
                out_r = float(m["output_per_m"])
                # Cloud multi-tenant billing:
                # - `fresh_tot` (new user turns/tool outputs) always pays 1.0x input rate.
                # - `cloud_cached_toks` (surviving `eff` fraction of local VRAM hits) pays `cached_per_m`.
                # - `cloud_cache_misses` (evicted by 5-min TTL / shard routing) pays `input_per_m * cw_mult`
                #   when cloud caching is enabled (e.g. Anthropic 1.25x 5-min cache-write fee), capped at plain
                #   uncached input so opting into caching never costs more than disabling it.
                cloud_cache_misses = max(0, reused_tot - cloud_cached_toks)
                if eff > 0:
                    prefix_cached_cost = (cloud_cached_toks / 1e6) * ca_r
                    prefix_miss_cost = (cloud_cache_misses / 1e6) * (in_r * cw_mult)
                    plain_prefix_cost = (reused_tot / 1e6) * in_r
                    if prefix_cached_cost + prefix_miss_cost > plain_prefix_cost:
                        cost_fresh = (prompt_tot / 1e6) * in_r
                        cost_cached = 0.0
                    else:
                        cost_fresh = (fresh_tot / 1e6) * in_r + prefix_miss_cost
                        cost_cached = prefix_cached_cost
                else:
                    cost_fresh = (prompt_tot / 1e6) * in_r
                    cost_cached = 0.0
                cost_output = (written_tot / 1e6) * out_r
                cloud_total = cost_fresh + cost_cached + cost_output
                # What cloud WOULD have cost if it magically had our dedicated Blackwell VRAM pinning (100% hit transfer)
                cloud_ideal_cache = (fresh_tot / 1e6) * in_r + (reused_tot / 1e6) * ca_r + cost_output
                vram_pin_advantage = max(0.0, cloud_total - cloud_ideal_cache)
                net_savings = cloud_total - elapsed_usd
                savings_pct = (net_savings / cloud_total * 100.0) if cloud_total > 0 else 0.0
                avg_per_query = (net_savings / req_cnt) if req_cnt > 0 else 0.0
                monthly_cloud = cloud_total * (720.0 / elapsed_hours) if elapsed_hours > 0 else 0.0
                monthly_net = monthly_cloud - usd_monthly
                annual_net = monthly_net * 12.0
                comparisons.append(
                    {
                        "key": m["key"],
                        "name": m["name"],
                        "subtitle": m["subtitle"],
                        "source_id": m.get("source_id", ""),
                        "color": m.get("color", "#18181b"),
                        "custom": bool(m.get("custom", False)),
                        "input_per_m": in_r,
                        "cached_per_m": ca_r,
                        "cache_write_mult": cw_mult,
                        "output_per_m": out_r,
                        "cost_fresh": round(cost_fresh, 4),
                        "cost_cached": round(cost_cached, 4),
                        "cost_output": round(cost_output, 4),
                        "cloud_total": round(cloud_total, 4),
                        "net_savings": round(net_savings, 4),
                        "savings_pct": round(savings_pct, 2),
                        "avg_per_query": round(avg_per_query, 5),
                        "cache_bonus": round(vram_pin_advantage, 4),
                        "monthly_cloud": round(monthly_cloud, 2),
                        "monthly_net": round(monthly_net, 2),
                        "annual_net": round(annual_net, 2),
                    }
                )

            eng = self.latest_basalt.get("engine") or {}
            live = self.latest_basalt.get("live") or {}
            slots = live.get("slots") or {}
            reqs_raw = self.latest_basalt.get("requests") or []
            recent_queries = []
            tok_s_vals = []
            for r in reqs_raw[:25]:
                pt = int(r.get("prompt_tokens") or 0)
                reused = min(pt, int(r.get("reused") or 0))
                fresh = max(0, pt - reused)
                ot = int(r.get("output_tokens") or 0)
                tps = float(r.get("decode_tok_s") or 0.0)
                if tps > 0:
                    tok_s_vals.append(tps)
                per_model_cost = {}
                q_cloud_cached = reused * eff
                q_cloud_misses = reused - q_cloud_cached
                for m in self.models:
                    in_r = float(m["input_per_m"])
                    ca_r = float(m["cached_per_m"])
                    cw_mult = float(m.get("cache_write_mult") or 1.0)
                    if eff > 0:
                        p_cost = min(
                            (reused / 1e6) * in_r,
                            (q_cloud_misses / 1e6) * (in_r * cw_mult) + (q_cloud_cached / 1e6) * ca_r,
                        )
                        c = (fresh / 1e6) * in_r + p_cost + (ot / 1e6) * float(m["output_per_m"])
                    else:
                        c = (pt / 1e6) * in_r + (ot / 1e6) * float(m["output_per_m"])
                    per_model_cost[m["key"]] = round(c, 5)
                recent_queries.append(
                    {
                        "id": r.get("id") or "-",
                        "time": r.get("time"),
                        "prompt_tokens": pt,
                        "reused": reused,
                        "cache_pct": round((reused / pt * 100.0) if pt > 0 else 0.0, 1),
                        "output_tokens": ot,
                        "ttft_s": round(float(r.get("ttft_s") or 0.0), 2),
                        "decode_tok_s": round(tps, 1),
                        "finish": r.get("finish") or "stop",
                        "costs": per_model_cost,
                    }
                )

            avg_tps = round(sum(tok_s_vals) / len(tok_s_vals), 1) if tok_s_vals else 0.0
            model_name = eng.get("model") or "cogitx-gemma4-12b"
            total_slots = int(slots.get("total") or eng.get("batch_slots") or 64)
            active_slots = int(slots.get("active") or 0)

            return {
                "now": now,
                "live": {
                    "ok": self.basalt_ok,
                    "error": self.basalt_error,
                    "state": live.get("state") or ("ready" if self.basalt_ok else "offline"),
                    "model": model_name,
                    "context": int(eng.get("max_context") or eng.get("context") or 131072),
                    "quant": eng.get("quant") or "FP8",
                    "kv": eng.get("kv") or "fp8",
                    "slots_total": total_slots,
                    "slots_active": active_slots,
                    "avg_tok_s": avg_tps,
                    "updated_at": self.basalt_updated_at,
                },
                "totals": {
                    "since": since,
                    "elapsed_hours": round(elapsed_hours, 4),
                    "baseline_active": baseline_active,
                    "requests": req_cnt,
                    "prompt_total": prompt_tot,
                    "prompt_fresh": fresh_tot,
                    "prompt_cached": reused_tot,
                    "output_total": written_tot,
                    "total_tokens": total_tokens,
                    "cache_hit_pct": round(cache_hit_pct, 1),
                },
                "local": {
                    "model": model_name,
                    "gpu_inr_monthly": self.local_gpu_inr_monthly,
                    "inr_per_usd": self.inr_per_usd,
                    "fx_custom": self.fx_custom,
                    "fx_updated_at": self.fx_updated_at,
                    "usd_monthly": round(usd_monthly, 2),
                    "usd_daily": round(usd_daily, 2),
                    "usd_hourly": round(usd_hourly, 4),
                    "elapsed_usd": round(elapsed_usd, 4),
                    "per_m_usd": round(per_m_usd, 4),
                },
                "pricing": {
                    "source": self.pricing_source,
                    "updated_at": self.pricing_updated_at,
                    "error": self.pricing_error,
                    "sync_interval_s": self.sync_interval_s,
                    "cloud_cache_efficiency_pct": round(self.cloud_cache_efficiency_pct, 1),
                    "cloud_cache_hit_pct": round(cloud_cache_hit_pct, 1),
                    "cloud_uncached_toks": cloud_uncached_toks,
                    "cloud_cached_toks": cloud_cached_toks,
                    "models": [dict(m) for m in self.models],
                },
                "comparisons": comparisons,
                "queries": recent_queries,
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CogitX-Speed Serving — Impact &amp; Token Savings</title>
<style>
  :root {
    --bg: #f6f5f1;
    --sidebar: #f2f1ec;
    --surface: #ffffff;
    --surface-soft: #faf9f6;
    --border: #e5e3dc;
    --border-strong: #1c1d21;
    --ink: #16171a;
    --muted: #6b6e76;
    --green-bg: #e7f4ec;
    --green-border: #bddfcb;
    --green-text: #166534;
    --green-solid: #1f6f43;
    --dark-pill: #181a20;
    --blue-soft: #eff6ff;
    --blue-text: #1d4ed8;
    --blue-border: #bfdbfe;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    font-size: 14px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }
  .tabular { font-variant-numeric: tabular-nums; }
  .shell {
    display: grid;
    grid-template-columns: 232px minmax(0, 1fr);
    min-height: 100vh;
  }
  aside {
    background: var(--sidebar);
    border-right: 1px solid var(--border);
    padding: 20px 14px;
    display: flex;
    flex-direction: column;
    position: sticky;
    top: 0;
    height: 100vh;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 8px 18px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
  }
  .brand-mark {
    width: 34px; height: 34px;
    border-radius: 9px;
    background: var(--dark-pill);
    color: #fff;
    font-weight: 700;
    font-size: 13px;
    display: grid; place-items: center;
    letter-spacing: 0.02em;
    flex-shrink: 0;
  }
  .brand-title { font-weight: 700; font-size: 13.5px; color: var(--ink); }
  .brand-sub { font-size: 11px; color: var(--muted); }
  .nav-group-label {
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--muted);
    padding: 12px 10px 6px;
  }
  .nav-link {
    display: flex; align-items: center; gap: 9px;
    padding: 8px 11px;
    border-radius: 8px;
    color: var(--ink);
    text-decoration: none;
    font-weight: 500;
    font-size: 13.5px;
    margin-bottom: 2px;
    transition: background 0.15s ease;
  }
  .nav-link:hover { background: rgba(24, 26, 32, 0.06); }
  .nav-link.active { background: var(--dark-pill); color: #fff; }
  .model-pill-side {
    display: flex; align-items: center; gap: 8px;
    padding: 8px 11px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    font-size: 12.5px;
    font-weight: 600;
    margin-top: 4px;
    word-break: break-all;
  }
  .side-meta {
    margin-top: 8px;
    padding: 8px 11px;
    font-size: 11.5px;
    color: var(--muted);
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 9px;
  }
  .side-footer {
    margin-top: auto;
    padding: 12px 10px 2px;
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
    display: flex; align-items: center; gap: 8px;
  }
  .live-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--green-solid);
    box-shadow: 0 0 0 3px rgba(31, 111, 67, 0.18);
    display: inline-block; flex-shrink: 0;
    animation: pulse 2s infinite;
  }
  @keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 3px rgba(31, 111, 67, 0.18); }
    50% { box-shadow: 0 0 0 6px rgba(31, 111, 67, 0.04); }
  }

  main {
    max-width: 1180px;
    width: 100%;
    margin: 0 auto;
    padding: 24px 32px 56px;
  }
  .top-row {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: 14px;
    margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 26px; font-weight: 750; letter-spacing: -0.02em; }
  .subtitle { margin: 4px 0 0; color: var(--muted); font-size: 13.5px; }
  .top-actions {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
  }
  .badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 11px;
    border-radius: 9px;
    font-size: 12px; font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
  }
  .badge-green-soft {
    background: var(--green-bg);
    border-color: var(--green-border);
    color: var(--green-text);
  }
  .badge-green-solid {
    background: var(--green-solid);
    border-color: var(--green-solid);
    color: #fff;
  }
  .badge-blue-soft {
    background: var(--blue-soft);
    border-color: var(--blue-border);
    color: var(--blue-text);
  }
  .btn {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 12px;
    border-radius: 9px;
    font-size: 12.5px; font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .btn:hover { background: var(--surface-soft); border-color: #c8c5bc; }
  .btn-primary {
    background: var(--green-solid);
    border-color: var(--green-solid);
    color: #fff;
  }
  .btn-primary:hover { background: #195b37; border-color: #195b37; }
  .btn-dark {
    background: var(--dark-pill);
    border-color: var(--dark-pill);
    color: #fff;
  }

  .hero-card {
    background: var(--surface);
    border: 1.5px solid var(--border-strong);
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 16px;
  }
  .eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink);
    display: flex; align-items: center; gap: 7px;
  }
  .hero-num-row {
    display: flex; align-items: baseline; gap: 10px;
    margin: 10px 0 6px;
    flex-wrap: wrap;
  }
  .hero-big {
    font-size: 40px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.08;
  }
  .hero-unit { font-size: 17px; color: var(--muted); font-weight: 500; }
  .hero-sub { color: var(--muted); font-size: 13px; margin-bottom: 18px; }
  .hero-stats {
    display: flex; flex-wrap: wrap; gap: 36px;
    padding-top: 14px;
    border-top: 1px solid var(--border);
  }
  .hstat-label { font-size: 12px; color: var(--muted); font-weight: 500; }
  .hstat-val { font-size: 28px; font-weight: 800; letter-spacing: -0.02em; margin: 2px 0; }
  .hstat-val.green { color: var(--green-text); }
  .hstat-note { font-size: 12px; color: var(--muted); }

  .controls-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }
  .model-tabs { display: flex; flex-wrap: wrap; gap: 7px; }
  .tab-pill {
    padding: 7px 13px;
    border-radius: 9px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .tab-pill:hover { border-color: #b9b6ac; }
  .tab-pill.active {
    background: var(--dark-pill);
    border-color: var(--dark-pill);
    color: #fff;
  }
  .live-status {
    display: inline-flex; align-items: center; gap: 7px;
    font-size: 12px; color: var(--muted);
  }

  .grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
  }
  .kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }
  .kpi-label {
    font-size: 11px; font-weight: 700; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--muted);
  }
  .kpi-val {
    font-size: 27px; font-weight: 800; letter-spacing: -0.02em;
    margin: 6px 0 4px;
  }
  .kpi-val.green { color: var(--green-text); }
  .kpi-sub { font-size: 12px; color: var(--muted); }

  .grid-2 {
    display: grid;
    grid-template-columns: 1.4fr 1fr;
    gap: 14px;
    margin-bottom: 16px;
    align-items: start;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
  }
  .card-head {
    display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
  }
  .card-title { margin: 0; font-size: 15.5px; font-weight: 750; letter-spacing: -0.01em; }
  .card-sub { margin: 2px 0 0; font-size: 12.5px; color: var(--muted); }

  .bar-list { display: flex; flex-direction: column; gap: 11px; margin-bottom: 16px; }
  .bar-meta {
    display: flex; justify-content: space-between; align-items: baseline;
    gap: 10px; margin-bottom: 4px; font-size: 12.5px;
  }
  .bar-name { font-weight: 650; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .live-chip {
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    padding: 1px 6px; border-radius: 999px;
    background: var(--green-bg); color: var(--green-text); border: 1px solid var(--green-border);
  }
  .custom-chip {
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    padding: 1px 6px; border-radius: 999px;
    background: #fef3c7; color: #92400e; border: 1px solid #fcd34d;
  }
  .bar-amt { color: var(--muted); font-size: 12px; white-space: nowrap; }
  .bar-track {
    height: 10px; border-radius: 999px; background: #eeede7; overflow: hidden;
  }
  .bar-fill {
    height: 100%; border-radius: 999px; transition: width 0.35s ease;
  }

  table {
    width: 100%; border-collapse: collapse; font-size: 12.5px;
  }
  th {
    text-align: left; font-size: 11px; font-weight: 700; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.04em;
    padding: 8px 6px; border-bottom: 1px solid var(--border);
  }
  th.num, td.num { text-align: right; }
  td {
    padding: 9px 6px; border-bottom: 1px solid #f0efe9; vertical-align: middle;
  }
  tr:last-child td { border-bottom: none; }
  tr.selected-row { background: #f2f8f4; }
  .model-cell-name { font-weight: 700; color: var(--ink); }
  .model-cell-rates { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .text-green { color: var(--green-text); font-weight: 700; }

  .kv-table td { padding: 7px 2px; font-size: 13px; }
  .kv-table td:last-child { text-align: right; font-weight: 600; }
  .kv-indent { padding-left: 14px !important; color: var(--muted); font-size: 12.5px !important; }
  .meter-wrap { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); }
  .meter-head {
    display: flex; justify-content: space-between; font-size: 12.5px; font-weight: 650; margin-bottom: 6px;
  }
  .meter { height: 9px; border-radius: 999px; background: #eeede7; overflow: hidden; }
  .meter-fill { height: 100%; background: var(--green-solid); border-radius: 999px; transition: width 0.35s ease; }
  .meter-fill.cloud-est { background: #64748b; }

  .realism-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px;
    padding: 9px 12px;
    margin-bottom: 14px;
    border-radius: 10px;
    background: var(--surface-soft);
    border: 1px solid var(--border);
  }
  .realism-info { font-size: 11.5px; color: var(--muted); line-height: 1.4; }
  .realism-info strong { color: var(--ink); }
  .seg-group {
    display: inline-flex; flex-wrap: wrap; gap: 4px;
    background: #eceae3; padding: 3px; border-radius: 8px;
  }
  .seg-btn {
    border: none; background: transparent; color: var(--muted);
    font-size: 11.5px; font-weight: 650; padding: 4px 9px; border-radius: 6px;
    cursor: pointer; transition: all 0.14s ease;
  }
  .seg-btn:hover { color: var(--ink); }
  .seg-btn.active {
    background: var(--surface); color: var(--ink);
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
  }

  .drawer {
    display: none;
    background: var(--surface);
    border: 1.5px solid var(--border-strong);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 16px;
  }
  .drawer.open { display: block; }
  .p-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
    gap: 12px;
    margin: 14px 0;
  }
  .p-box {
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
  }
  .p-box-title {
    font-weight: 700; font-size: 12.5px; margin-bottom: 8px;
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
  }
  .p-field { margin-bottom: 7px; }
  .p-field label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 2px; font-weight: 600; }
  .p-field input {
    width: 100%; padding: 6px 8px; border-radius: 7px;
    border: 1px solid var(--border); background: #fff; font-size: 12.5px;
    color: var(--ink);
  }
  .drawer-actions {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    padding-top: 10px; border-top: 1px solid var(--border);
  }

  .feed-card { padding: 0; overflow: hidden; }
  .feed-head {
    padding: 14px 20px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    cursor: pointer; user-select: none;
  }
  .feed-head:hover { background: var(--surface-soft); }
  .feed-body { display: none; padding: 0 20px 16px; border-top: 1px solid var(--border); overflow-x: auto; }
  .feed-body.open { display: block; }

  @media (max-width: 960px) {
    .grid-2 { grid-template-columns: 1fr; }
    .grid-3 { grid-template-columns: 1fr; }
  }
  @media (max-width: 900px) {
    .shell { grid-template-columns: 1fr; }
    aside { display: none; }
    main { padding: 18px 16px 40px; }
  }
</style>
</head>
<body>
<div class="shell">
  <aside>
    <div class="brand">
      <div class="brand-mark">CS</div>
      <div>
        <div class="brand-title">CogitX-Speed Serving</div>
        <div class="brand-sub">High-Speed Local Inference</div>
      </div>
    </div>

    <div class="nav-group-label">Performance</div>
    <a class="nav-link active" href="#impact" onclick="setNav(this)">Impact</a>
    <a class="nav-link" href="#comparison" onclick="setNav(this)">Cloud Comparison</a>
    <a class="nav-link" href="#live-feed" onclick="setNav(this)">Live Queries</a>

    <div class="nav-group-label" style="margin-top: 10px;">Local Model</div>
    <div class="model-pill-side">
      <span class="live-dot"></span>
      <span id="sideModelName">cogitx-gemma4-12b</span>
    </div>
    <div class="side-meta tabular" id="sideMeta">
      128K ctx · FP8 KV · 64 slots
    </div>

    <div class="nav-group-label" style="margin-top: 10px;">Server</div>
    <a class="nav-link" href="/console" style="font-size:12.5px; color:var(--muted);">← CogitX-Speed Console</a>

    <div class="side-footer">
      <span class="live-dot"></span>
      <span>Runs locally · 0 cloud tokens</span>
    </div>
  </aside>

  <main id="impact">
    <div class="top-row">
      <div>
        <h1>Impact</h1>
        <p class="subtitle">The work <strong id="topModelName">cogitx-gemma4-12b</strong> did on this server, measured live.</p>
      </div>
      <div class="top-actions">
        <span class="badge badge-green-soft">🛡 Model calls stay on this server</span>
        <span class="badge badge-green-solid">✓ Measured on this VM</span>
        <button class="btn" id="syncBtn" onclick="syncLivePrices(false)">↻ Sync Live Prices</button>
        <button class="btn" onclick="togglePricing()">⚙ Edit Rates</button>
        <button class="btn" id="resetBtn" onclick="toggleBaseline()">↺ Start From 0</button>
      </div>
    </div>

    <div id="pricingDrawer" class="drawer">
      <div class="card-head" style="margin-bottom: 6px;">
        <div>
          <h3 class="card-title">Live Cloud Reference Pricing &amp; Local GPU Cost</h3>
          <p class="card-sub" id="pricingSourceLine">Auto-synced live from OpenRouter API (GPT, Claude Opus, Gemini Frontier) + live USD/INR FX.</p>
        </div>
        <button class="btn" onclick="syncLivePrices(true)">↻ Reset All to Live API Prices</button>
      </div>
      <div class="p-grid" id="pricingGrid"></div>
      <div class="drawer-actions">
        <span class="card-sub" id="gpuHelperNote"></span>
        <div style="display:flex; gap:8px;">
          <button class="btn" onclick="togglePricing()">Cancel</button>
          <button class="btn btn-primary" onclick="savePricing()">Save Rates</button>
        </div>
      </div>
    </div>

    <section class="hero-card">
      <div class="eyebrow">🛡 ABSOLUTE TOTAL TOKENS SAVED BY LOCAL PROCESSING</div>
      <div class="hero-num-row">
        <span class="hero-big tabular" id="heroTokens">0</span>
        <span class="hero-unit">tokens</span>
      </div>
      <div class="hero-sub tabular" id="heroSub">0 input (0 cached) + 0 output tokens across 0 local queries · 0 cloud tokens sent</div>
      <div class="hero-stats">
        <div>
          <div class="hstat-label">Net Cloud Cost Saved</div>
          <div class="hstat-val green tabular" id="heroNetSaved">$0.00</div>
          <div class="hstat-note tabular" id="heroNetSub">vs Frontier · 0.0% saved after local GPU</div>
        </div>
        <div>
          <div class="hstat-label">Avg Saved / Query</div>
          <div class="hstat-val tabular" id="heroAvgQuery">$0.0000</div>
          <div class="hstat-note" id="heroAvgSub">per local inference</div>
        </div>
      </div>
    </section>

    <div class="controls-bar">
      <div class="model-tabs" id="modelTabs"></div>
      <div class="live-status tabular">
        <span class="live-dot" id="liveDot"></span>
        <span id="liveStatusText">Live · Connecting...</span>
      </div>
    </div>

    <div class="grid-3">
      <div class="kpi-card">
        <div class="kpi-label" id="kpiCloudLabel">CLOUD API EQUIVALENT</div>
        <div class="kpi-val tabular" id="kpiCloudVal">$0.00</div>
        <div class="kpi-sub tabular" id="kpiCloudSub">In $0.00 · Cache $0.00 · Out $0.00</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label" id="kpiLocalLabel">LOCAL GPU COST (₹94,000 / MO)</div>
        <div class="kpi-val tabular" id="kpiLocalVal">$0.00</div>
        <div class="kpi-sub tabular" id="kpiLocalSub">₹94,000/mo</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">PROJECTED MONTHLY NET SAVINGS</div>
        <div class="kpi-val green tabular" id="kpiProjVal">$0.00 / mo</div>
        <div class="kpi-sub tabular" id="kpiProjSub">Run-rate cloud $0/mo − GPU</div>
      </div>
    </div>

    <div class="grid-2" id="comparison">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title" id="compTitle">Cloud Cost vs Local cogitx-gemma4-12b</h2>
            <p class="card-sub" id="compSub">Real token usage billed at live GPT, Claude Opus &amp; Gemini frontier API rates vs local GPU</p>
          </div>
          <span class="badge badge-green-soft tabular" id="savedPctBadge">0.0% cheaper</span>
        </div>

        <div class="realism-bar">
          <div class="realism-info tabular" id="realismInfo">
            <strong>Cloud Cache Realism:</strong> Multi-tenant cloud APIs expire KV prefixes (~5m TTL / shard routing) instead of pinning 24 roots in dedicated VRAM.
          </div>
          <div class="seg-group" id="cloudEffToggle">
            <button type="button" class="seg-btn" data-eff="0" onclick="setCloudCacheEff(0)">0% Full Input</button>
            <button type="button" class="seg-btn active" data-eff="25" onclick="setCloudCacheEff(25)">25% Realistic Cloud</button>
            <button type="button" class="seg-btn" data-eff="100" onclick="setCloudCacheEff(100)">100% Ideal Cloud</button>
          </div>
        </div>

        <div class="bar-list" id="compBars"></div>

        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th>Reference Model</th>
                <th class="num">Fresh In</th>
                <th class="num">Cached In</th>
                <th class="num">Output</th>
                <th class="num">Cloud Total</th>
                <th class="num">Net Saved</th>
              </tr>
            </thead>
            <tbody id="compRows" class="tabular"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Local Token Breakdown</h2>
            <p class="card-sub tabular" id="breakdownSince">All-time since --</p>
          </div>
        </div>
        <table class="kv-table tabular">
          <tbody>
            <tr><td>Local Model</td><td id="kvModel">cogitx-gemma4-12b</td></tr>
            <tr><td>Total Input Tokens</td><td id="kvPrompt">0</td></tr>
            <tr><td class="kv-indent">↳ Fresh Prefill</td><td id="kvFresh">0</td></tr>
            <tr><td class="kv-indent">↳ Prefix Cache Hits</td><td class="text-green" id="kvCached">0</td></tr>
            <tr><td>Total Output Tokens</td><td id="kvOutput">0</td></tr>
            <tr><td><strong>Total Local Tokens</strong></td><td id="kvTotal"><strong>0</strong></td></tr>
            <tr><td>Local Queries Served</td><td id="kvReqs">0</td></tr>
            <tr><td>Effective Local Cost / 1M</td><td class="text-green" id="kvPerM">$0.0000 / 1M</td></tr>
            <tr><td title="Extra cloud API cost avoided because our dedicated Blackwell GPU permanently pins prefixes in VRAM instead of suffering multi-tenant 5-min TTL misses &amp; cache-write fees">Dedicated VRAM Pinning Bonus</td><td class="text-green" id="kvCacheBonus">$0.00</td></tr>
          </tbody>
        </table>
        <div class="meter-wrap">
          <div class="meter-head">
            <span>Dedicated Local VRAM Cache Hit</span>
            <span class="tabular text-green" id="cachePctText">0.0%</span>
          </div>
          <div class="meter"><div class="meter-fill" id="cacheMeter" style="width:0%"></div></div>
          <div class="meter-head" style="margin-top:10px; font-weight:500; color:var(--muted);">
            <span id="cloudCacheLabel">Est. Multi-Tenant Cloud Cache Hit</span>
            <span class="tabular" id="cloudCachePctText">0.0%</span>
          </div>
          <div class="meter"><div class="meter-fill cloud-est" id="cloudCacheMeter" style="width:0%"></div></div>
        </div>
      </div>
    </div>

    <div class="card feed-card" id="live-feed">
      <div class="feed-head" onclick="toggleFeed()">
        <div style="display:flex; align-items:center; gap:10px;">
          <span id="feedChevron" style="font-size:13px; color:var(--muted);">▸</span>
          <div>
            <div class="card-title" id="feedTitle">Live Local Queries (0 recent)</div>
            <div class="card-sub" id="feedSub">Click to expand recent requests on cogitx-gemma4-12b (auto-updates every second)</div>
          </div>
        </div>
        <div style="display:flex; align-items:center; gap:8px;">
          <span class="badge badge-green-soft tabular" id="avgTpsBadge">0.0 tok/s avg</span>
          <button class="btn" id="feedToggleBtn" type="button">Expand</button>
        </div>
      </div>
      <div class="feed-body" id="feedBody">
        <table>
          <thead>
            <tr>
              <th>Query</th>
              <th class="num">Input Tokens</th>
              <th class="num">Cache Hit</th>
              <th class="num">Output Tokens</th>
              <th class="num">TTFT</th>
              <th class="num">Speed</th>
              <th class="num" id="feedSavedCol">Cloud Saved</th>
            </tr>
          </thead>
          <tbody id="feedRows" class="tabular"></tbody>
        </table>
      </div>
    </div>
  </main>
</div>

<script>
const API_BASE = window.location.port === "8002" ? "" : "/impact";
let selectedKey = localStorage.getItem("cx_selected_model") || "gpt";
let lastData = null;
let feedOpen = false;
let pricingOpen = false;

const fmtInt = (n) => Math.round(n || 0).toLocaleString("en-US");
const fmtCompact = (n, decimals = 2) => {
  const v = Number(n || 0);
  const abs = Math.abs(v);
  const sign = v < 0 ? "-" : "";
  const trim = (x, d) => x.toFixed(d).replace(/\.0+$/, "").replace(/(\.\d*[1-9])0+$/, "$1");
  if (abs >= 1e12) return sign + trim(abs / 1e12, decimals) + "T";
  if (abs >= 1e9) return sign + trim(abs / 1e9, decimals) + "B";
  if (abs >= 1e6) return sign + trim(abs / 1e6, decimals) + "M";
  if (abs >= 1e3) return sign + trim(abs / 1e3, abs >= 1e5 ? 1 : decimals) + "K";
  return sign + Math.round(abs).toLocaleString("en-US");
};
const fmtMoney = (n, d = 2) => {
  const v = Number(n || 0);
  const sign = v < 0 ? "-" : "";
  return sign + "$" + Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
};
const fmtRate = (n) => {
  const v = Number(n || 0);
  if (v === 0) return "$0";
  if (Number.isInteger(v)) return "$" + v;
  return "$" + v.toFixed(v < 1 ? 3 : 2).replace(/0+$/, "").replace(/\.$/, "");
};
const fmtTime = (ts) => {
  if (!ts) return "--";
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString("en-GB", { hour12: false });
};
const fmtDateTime = (ts) => {
  if (!ts) return "--";
  const d = new Date(ts * 1000);
  return d.toLocaleDateString("en-GB") + ", " + d.toLocaleTimeString("en-GB", { hour12: false });
};

function setNav(el) {
  document.querySelectorAll(".nav-link").forEach((a) => a.classList.remove("active"));
  el.classList.add("active");
}

function selectModel(key) {
  selectedKey = key;
  localStorage.setItem("cx_selected_model", key);
  if (lastData) render(lastData);
}

function toggleFeed() {
  feedOpen = !feedOpen;
  document.getElementById("feedBody").classList.toggle("open", feedOpen);
  document.getElementById("feedChevron").textContent = feedOpen ? "▾" : "▸";
  document.getElementById("feedToggleBtn").textContent = feedOpen ? "Collapse" : "Expand";
}

function togglePricing() {
  pricingOpen = !pricingOpen;
  const drawer = document.getElementById("pricingDrawer");
  drawer.classList.toggle("open", pricingOpen);
  if (pricingOpen && lastData) buildPricingForm(lastData);
}

function buildPricingForm(data) {
  const grid = document.getElementById("pricingGrid");
  const models = data.pricing.models || [];
  const loc = data.local;
  let html = "";
  for (const m of models) {
    const chip = m.custom
      ? `<span class="custom-chip">Custom</span>`
      : `<span class="live-chip">Live</span>`;
    html += `
      <div class="p-box" data-key="${m.key}">
        <div class="p-box-title"><span>${m.subtitle || m.name}</span>${chip}</div>
        <div style="font-size:10.5px; color:var(--muted); margin:-4px 0 8px;">ID: <code>${m.source_id || "manual"}</code></div>
        <div class="p-field"><label>Name</label><input type="text" data-field="name" value="${escapeAttr(m.name)}" /></div>
        <div class="p-field"><label>Input ($/1M)</label><input type="number" step="0.01" min="0" data-field="input_per_m" value="${m.input_per_m}" /></div>
        <div class="p-field"><label>Cached Input ($/1M)</label><input type="number" step="0.01" min="0" data-field="cached_per_m" value="${m.cached_per_m}" /></div>
        <div class="p-field"><label>Output ($/1M)</label><input type="number" step="0.01" min="0" data-field="output_per_m" value="${m.output_per_m}" /></div>
      </div>`;
  }
  const fxChip = loc.fx_custom ? `<span class="custom-chip">Custom</span>` : `<span class="live-chip">Live FX</span>`;
  const cloudEff = data.pricing.cloud_cache_efficiency_pct ?? 25;
  html += `
    <div class="p-box" id="localGpuBox">
      <div class="p-box-title"><span>Local GPU &amp; Cache Model</span>${fxChip}</div>
      <div class="p-field"><label>Monthly GPU Cost (INR ₹)</label><input type="number" step="500" min="0" id="gpuInrInput" value="${loc.gpu_inr_monthly}" oninput="updateGpuHelper()" /></div>
      <div class="p-field"><label>Exchange Rate (INR per $1 USD)</label><input type="number" step="0.1" min="1" id="fxInput" value="${loc.inr_per_usd}" oninput="updateGpuHelper()" /></div>
      <div class="p-field"><label>Cloud Cache Survival vs Local VRAM (%)</label><input type="number" step="5" min="0" max="100" id="cloudEffInput" value="${cloudEff}" /></div>
      <div class="card-sub" style="margin-top:6px;" id="gpuBoxNote"></div>
    </div>`;
  grid.innerHTML = html;
  const syncStr = data.pricing.updated_at ? `Last live sync ${fmtDateTime(data.pricing.updated_at)} via ${data.pricing.source}` : "Using default rates";
  document.getElementById("pricingSourceLine").textContent = syncStr + (data.pricing.error ? ` (${data.pricing.error})` : "");
  updateGpuHelper();
}

function updateGpuHelper() {
  const inr = Number(document.getElementById("gpuInrInput")?.value || 94000);
  const fx = Math.max(1, Number(document.getElementById("fxInput")?.value || 93.63));
  const usd = inr / fx;
  const hr = usd / 720;
  const txt = `₹${fmtInt(inr)} / ${fx.toFixed(2)} ≈ ${fmtMoney(usd)}/mo (${fmtMoney(hr)}/hr)`;
  const n1 = document.getElementById("gpuBoxNote");
  const n2 = document.getElementById("gpuHelperNote");
  if (n1) n1.textContent = txt;
  if (n2) n2.textContent = txt;
}

function escapeAttr(s) {
  return String(s || "").replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
}

async function savePricing() {
  const boxes = document.querySelectorAll("#pricingGrid .p-box[data-key]");
  const models = [];
  boxes.forEach((box) => {
    const key = box.getAttribute("data-key");
    models.push({
      key,
      name: box.querySelector('[data-field="name"]').value.trim(),
      input_per_m: Number(box.querySelector('[data-field="input_per_m"]').value),
      cached_per_m: Number(box.querySelector('[data-field="cached_per_m"]').value),
      output_per_m: Number(box.querySelector('[data-field="output_per_m"]').value),
    });
  });
  const body = {
    models,
    local_gpu_inr_monthly: Number(document.getElementById("gpuInrInput").value),
    inr_per_usd: Number(document.getElementById("fxInput").value),
    cloud_cache_efficiency_pct: Number(document.getElementById("cloudEffInput").value),
  };
  await fetch(API_BASE + "/api/pricing", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  pricingOpen = false;
  document.getElementById("pricingDrawer").classList.remove("open");
  poll();
}

async function setCloudCacheEff(pct) {
  await fetch(API_BASE + "/api/pricing", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cloud_cache_efficiency_pct: pct }),
  });
  poll();
}

async function syncLivePrices(force) {
  const btn = document.getElementById("syncBtn");
  const prev = btn.textContent;
  btn.textContent = "↻ Syncing...";
  btn.disabled = true;
  try {
    await fetch(API_BASE + "/api/pricing/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force: !!force }),
    });
    await poll();
    if (pricingOpen && lastData) buildPricingForm(lastData);
  } finally {
    btn.textContent = prev;
    btn.disabled = false;
  }
}

async function toggleBaseline() {
  await fetch(API_BASE + "/api/baseline/toggle", { method: "POST" });
  poll();
}

function render(d) {
  lastData = d;
  const comps = d.comparisons || [];
  let sel = comps.find((c) => c.key === selectedKey) || comps[0];
  if (sel) selectedKey = sel.key;

  const t = d.totals;
  const loc = d.local;
  const lv = d.live;

  document.getElementById("sideModelName").textContent = lv.model;
  document.getElementById("topModelName").textContent = lv.model;
  document.getElementById("sideMeta").textContent =
    `${Math.round((lv.context || 131072) / 1024)}K ctx · ${(lv.kv || "fp8").toUpperCase()} KV · ${lv.slots_total} slots`;

  document.getElementById("resetBtn").textContent = t.baseline_active ? "↺ Show All-Time" : "↺ Start From 0";

  const heroEl = document.getElementById("heroTokens");
  heroEl.textContent = fmtCompact(t.total_tokens, 2);
  heroEl.title = `${fmtInt(t.total_tokens)} exact tokens`;
  const heroSubEl = document.getElementById("heroSub");
  heroSubEl.textContent =
    `${fmtCompact(t.prompt_total, 2)} input (${fmtCompact(t.prompt_cached, 2)} cached) + ${fmtCompact(t.output_total, 2)} output tokens across ${fmtCompact(t.requests, 1)} local queries · 0 cloud tokens sent`;
  heroSubEl.title =
    `${fmtInt(t.prompt_total)} input (${fmtInt(t.prompt_cached)} cached) + ${fmtInt(t.output_total)} output across ${fmtInt(t.requests)} queries`;

  if (sel) {
    document.getElementById("heroNetSaved").textContent = fmtMoney(sel.net_savings);
    document.getElementById("heroNetSub").textContent =
      `vs ${sel.name} · ${sel.savings_pct.toFixed(1)}% saved after local GPU`;
    document.getElementById("heroAvgQuery").textContent = fmtMoney(sel.avg_per_query, 4);
    document.getElementById("heroAvgSub").textContent = `per local inference (${sel.name})`;

    document.getElementById("kpiCloudLabel").textContent = `CLOUD API EQUIVALENT (${sel.name.toUpperCase()})`;
    document.getElementById("kpiCloudVal").textContent = fmtMoney(sel.cloud_total);
    document.getElementById("kpiCloudSub").textContent =
      `In ${fmtMoney(sel.cost_fresh)} · Cache ${fmtMoney(sel.cost_cached)} · Out ${fmtMoney(sel.cost_output)}`;

    document.getElementById("kpiProjVal").textContent = `${fmtMoney(sel.monthly_net)} / mo`;
    document.getElementById("kpiProjSub").textContent =
      `Run-rate cloud ${fmtMoney(sel.monthly_cloud, 1)}/mo − ${fmtMoney(loc.usd_monthly, 0)} GPU · ${fmtMoney(sel.annual_net)}/yr`;

    document.getElementById("savedPctBadge").textContent =
      `${sel.savings_pct.toFixed(1)}% cheaper than ${sel.name}`;
    document.getElementById("kvCacheBonus").textContent = fmtMoney(sel.cache_bonus);
    document.getElementById("feedSavedCol").textContent = `Cloud Saved (${sel.name})`;
  }

  document.getElementById("kpiLocalLabel").textContent = `LOCAL GPU COST (₹${fmtInt(loc.gpu_inr_monthly)} / MO)`;
  document.getElementById("kpiLocalVal").textContent = fmtMoney(loc.elapsed_usd);
  document.getElementById("kpiLocalSub").textContent =
    `₹${fmtInt(loc.gpu_inr_monthly)}/mo = ${fmtMoney(loc.usd_monthly)}/mo (${fmtMoney(loc.usd_hourly)}/hr × ${t.elapsed_hours.toFixed(1)}h · ₹${loc.inr_per_usd}/$)`;

  // Model selector tabs
  document.getElementById("modelTabs").innerHTML = comps
    .map((c) => {
      const cls = c.key === selectedKey ? "tab-pill active" : "tab-pill";
      return `<button class="${cls}" onclick="selectModel('${c.key}')">vs ${c.name} (${fmtRate(c.input_per_m)}/${fmtRate(c.output_per_m)})</button>`;
    })
    .join("");

  // Live status line
  const priceTag = d.pricing.updated_at ? `Prices synced ${fmtTime(d.pricing.updated_at)}` : "Prices default";
  const stateLabel = lv.ok
    ? `${lv.slots_active > 0 ? `Running (${lv.slots_active}/${lv.slots_total} slots)` : `Ready (${lv.slots_total} slots)`}`
    : "Engine offline";
  document.getElementById("liveStatusText").textContent =
    `Live · ${stateLabel} · ${priceTag} · Updated ${fmtTime(d.now)}`;

  // Comparison card
  const effPct = Number(d.pricing.cloud_cache_efficiency_pct ?? 25);
  const cloudHitPct = Number(d.pricing.cloud_cache_hit_pct ?? 0);
  document.getElementById("compTitle").textContent = `Cloud Cost vs Local ${lv.model}`;
  document.getElementById("compSub").textContent =
    `Live frontier API rates (GPT · Opus · Gemini) vs ₹${fmtInt(loc.gpu_inr_monthly)}/mo dedicated GPU`;

  const modeNote = effPct === 0
    ? `<strong>No Cloud Cache (0%):</strong> All prompt tokens billed at standard uncached input rates (multi-tenant cold routing across experiences).`
    : effPct >= 99.5
      ? `<strong>Ideal Cloud Cache (100%):</strong> Best-case cloud assumption matching our ${t.cache_hit_pct.toFixed(1)}% dedicated VRAM hit rate (ignores 5-min TTLs &amp; eviction; Opus +25% cache write).`
      : `<strong>Realistic Multi-Tenant Cloud (${effPct.toFixed(0)}% survival):</strong> Cloud retains ~${cloudHitPct.toFixed(1)}% effective cache hit vs our <strong>${t.cache_hit_pct.toFixed(1)}%</strong> permanent Blackwell VRAM pinning (5-min TTL / shard misses; Opus 1.25× cache write).`;
  document.getElementById("realismInfo").innerHTML = modeNote;
  document.querySelectorAll("#cloudEffToggle .seg-btn").forEach((btn) => {
    const v = Number(btn.getAttribute("data-eff"));
    btn.classList.toggle("active", Math.abs(v - effPct) < 0.5);
  });

  const maxCost = Math.max(loc.elapsed_usd, ...comps.map((c) => c.cloud_total), 0.0001);
  let barsHtml = "";
  for (const c of comps) {
    const pct = Math.min(100, Math.max(1.5, (c.cloud_total / maxCost) * 100));
    const chip = c.custom ? `<span class="custom-chip">Custom</span>` : `<span class="live-chip">Live</span>`;
    barsHtml += `
      <div class="bar-row">
        <div class="bar-meta">
          <span class="bar-name">${c.name} <span style="font-weight:400; color:var(--muted);">(${c.subtitle})</span> ${chip}</span>
          <span class="bar-amt tabular"><strong>${fmtMoney(c.cloud_total)}</strong> (net save ${fmtMoney(c.net_savings)})</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%; background:${c.color};"></div></div>
      </div>`;
  }
  const localPct = Math.min(100, Math.max(1.5, (loc.elapsed_usd / maxCost) * 100));
  barsHtml += `
    <div class="bar-row">
      <div class="bar-meta">
        <span class="bar-name">${lv.model} <span style="font-weight:400; color:var(--muted);">(Local GPU)</span></span>
        <span class="bar-amt tabular"><strong>${fmtMoney(loc.elapsed_usd)}</strong> (₹${fmtInt(loc.gpu_inr_monthly)}/mo · ${fmtMoney(loc.usd_hourly)}/hr)</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${localPct.toFixed(1)}%; background:var(--green-solid);"></div></div>
    </div>`;
  document.getElementById("compBars").innerHTML = barsHtml;

  document.getElementById("compRows").innerHTML = comps
    .map((c) => {
      const cls = c.key === selectedKey ? "selected-row" : "";
      const cwTag = (c.cache_write_mult > 1 && effPct > 0) ? ` (${c.cache_write_mult}× write)` : "";
      return `
        <tr class="${cls}" style="cursor:pointer;" onclick="selectModel('${c.key}')">
          <td>
            <div class="model-cell-name">${c.name}</div>
            <div class="model-cell-rates">${fmtRate(c.input_per_m)}${cwTag} / ${fmtRate(c.cached_per_m)} / ${fmtRate(c.output_per_m)} per 1M</div>
          </td>
          <td class="num">${fmtMoney(c.cost_fresh)}</td>
          <td class="num">${fmtMoney(c.cost_cached)}</td>
          <td class="num">${fmtMoney(c.cost_output)}</td>
          <td class="num"><strong>${fmtMoney(c.cloud_total)}</strong></td>
          <td class="num text-green">${fmtMoney(c.net_savings)}</td>
        </tr>`;
    })
    .join("");

  // Local Token Breakdown
  document.getElementById("breakdownSince").textContent =
    `${t.baseline_active ? "Session since" : "All-time since"} ${fmtDateTime(t.since)}`;
  const setTok = (id, val, bold = false) => {
    const el = document.getElementById(id);
    const txt = fmtCompact(val, 2);
    el.innerHTML = bold ? `<strong>${txt}</strong>` : txt;
    el.title = `${fmtInt(val)} exact`;
  };
  document.getElementById("kvModel").textContent = lv.model;
  setTok("kvPrompt", t.prompt_total);
  setTok("kvFresh", t.prompt_fresh);
  setTok("kvCached", t.prompt_cached);
  setTok("kvOutput", t.output_total);
  setTok("kvTotal", t.total_tokens, true);
  setTok("kvReqs", t.requests);
  document.getElementById("kvPerM").textContent = `${fmtMoney(loc.per_m_usd, 4)} / 1M`;
  document.getElementById("cachePctText").textContent = `${t.cache_hit_pct.toFixed(1)}%`;
  document.getElementById("cacheMeter").style.width = `${Math.min(100, t.cache_hit_pct)}%`;
  document.getElementById("cloudCacheLabel").textContent =
    `Est. Multi-Tenant Cloud Cache Hit (${effPct.toFixed(0)}% survival)`;
  document.getElementById("cloudCachePctText").textContent = `${cloudHitPct.toFixed(1)}%`;
  document.getElementById("cloudCacheMeter").style.width = `${Math.min(100, cloudHitPct)}%`;

  // Live Queries feed
  const qs = d.queries || [];
  document.getElementById("feedTitle").textContent = `Live Local Queries (${qs.length} recent)`;
  document.getElementById("feedSub").textContent =
    `Click to expand recent requests on ${lv.model} (auto-updates every second)`;
  document.getElementById("avgTpsBadge").textContent = `${lv.avg_tok_s.toFixed(1)} tok/s avg`;
  document.getElementById("feedRows").innerHTML = qs
    .map((q) => {
      const saved = (q.costs && sel) ? (q.costs[sel.key] || 0) : 0;
      return `
        <tr>
          <td><strong>${q.id}</strong></td>
          <td class="num" title="${fmtInt(q.prompt_tokens)}">${fmtCompact(q.prompt_tokens, 2)}</td>
          <td class="num text-green">${q.cache_pct.toFixed(1)}%</td>
          <td class="num" title="${fmtInt(q.output_tokens)}">${fmtCompact(q.output_tokens, 2)}</td>
          <td class="num">${q.ttft_s.toFixed(2)}s</td>
          <td class="num">${q.decode_tok_s.toFixed(1)} tok/s</td>
          <td class="num text-green">${fmtMoney(saved, 4)}</td>
        </tr>`;
    })
    .join("");
}

async function poll() {
  try {
    const r = await fetch(API_BASE + "/api/data", { cache: "no-store" });
    if (!r.ok) return;
    const data = await r.json();
    render(data);
  } catch (e) {
    // ignore transient poll errors
  }
}

poll();
setInterval(poll, 1000);
</script>
</body>
</html>
"""


def make_handler(state: DashboardState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0 or length > 65536:
                return {}
            raw = self.rfile.read(length)
            try:
                val = json.loads(raw.decode("utf-8"))
                return val if isinstance(val, dict) else {}
            except json.JSONDecodeError:
                return {}

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/data":
                self._send_json(200, state.snapshot())
                return
            if path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            body = self._read_json()
            if path == "/api/pricing":
                state.update_pricing(body)
                self._send_json(200, {"ok": True, "snapshot": state.snapshot()})
                return
            if path == "/api/pricing/sync":
                res = state.sync_live_pricing(force_reset_custom=bool(body.get("force", False)))
                self._send_json(200, res)
                return
            if path == "/api/baseline/toggle":
                active = state.toggle_baseline()
                self._send_json(200, {"ok": True, "baseline_active": active})
                return
            self._send_json(404, {"error": "not found"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="CogitX-Speed Impact & Token Savings Dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--basalt-url", default="http://127.0.0.1:8001")
    parser.add_argument("--state-file", default="/root/cspeed/impact_dashboard_state.json")
    parser.add_argument("--sync-interval", type=int, default=600, help="Seconds between live OpenRouter price syncs")
    args = parser.parse_args()

    state = DashboardState(args.basalt_url, Path(args.state_file), sync_interval_s=args.sync_interval)
    state.poll_basalt_once()
    sync_res = state.sync_live_pricing(force_reset_custom=False)
    print(f"[dashboard] initial live price sync: {sync_res}", flush=True)

    def basalt_loop() -> None:
        while True:
            time.sleep(1.0)
            state.poll_basalt_once()

    def pricing_loop() -> None:
        while True:
            time.sleep(max(60, args.sync_interval))
            state.sync_live_pricing(force_reset_custom=False)

    threading.Thread(target=basalt_loop, daemon=True).start()
    threading.Thread(target=pricing_loop, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[dashboard] serving on http://{args.host}:{args.port} (polling {args.basalt_url})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
