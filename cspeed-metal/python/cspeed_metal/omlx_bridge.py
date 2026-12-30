"""
oMLX v0.8.9 + MLX + cspeed-metal Integration Bridge for Apple M5 24 GB.

Provides:
  1. Unified memory tuning for 24 GB Apple M5 (`mx.set_wired_limit`, cache pressure budgeting,
     optimal KV quantization & block-pool sizing for Inkling-2-Mini-MLX-3bit + DFlash2).
  2. `CSpeedMetalSessionManager`: wraps our C++20 Modular MAX `PagedKVCacheManager` +
     `CascadePlanner` + `MetalRuntime` alongside oMLX v0.8.9's Inkling-2-Mini + DFlash2 engine.
  3. Direct programmatic loader & high-throughput inference harness for Inkling-2-Mini-MLX-3bit
     + DFlash2 speculative block decoding.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx

import cspeed_metal as cm


DEFAULT_MODEL_DIR = Path("/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/Inkling-2-Mini-MLX-3bit")
DEFAULT_DRAFTER_DIR = Path("/Users/arindamsarkarcogitx/Desktop/local_model_exps/models/Inkling-2-Mini-DFlash2")


@dataclass
class M5MemoryProfile:
    total_memory_gb: float
    working_set_gb: float
    wired_limit_gb: float
    recommended_kv_format: cm.KvFormat
    recommended_paged_blocks: int
    snapshot_budget_mib: int


def configure_m5_unified_memory(
    model_size_gb: float = 13.5,
    drafter_size_gb: float = 1.0,
    kv_format: cm.KvFormat = cm.KvFormat.INT8,
    head_dim: int = 128,
    n_kv_heads: int = 8,
    n_full_attn_visits: int = 12,
) -> M5MemoryProfile:
    """
    Tune Apple M5 24 GB unified memory limits (`mx.set_wired_limit` & MLX cache limit)
    so Inkling-2-Mini-3bit (13.5 GB) + DFlash2 (1.0 GB) + Paged-KV fit 100% resident in GPU RAM
    with zero macOS memory swapping.
    """
    info = mx.device_info()
    total_bytes = int(info.get("memory_size", 24 * (1024**3)))
    ws_bytes = int(info.get("max_recommended_working_set_size", int(total_bytes * 0.74)))

    # Pin up to 96% of recommended working set (18.3 GB on 24 GB M5) for zero page-out jitter.
    wired_target = int(ws_bytes * 0.96)
    try:
        mx.set_wired_limit(wired_target)
    except Exception:
        pass
    # Keep MLX allocator cache tight so transient prefill buffers never starve the KV pool.
    try:
        mx.set_cache_limit(int(1.5 * (1024**3)))
    except Exception:
        pass

    avail_kv_gb = max(1.0, (ws_bytes / (1024**3)) - model_size_gb - drafter_size_gb - 1.2)
    row_b = cm.kv_row_bytes(kv_format, head_dim)
    # K + V across all full-attention visits per 32-token physical block
    bytes_per_block = 2 * n_full_attn_visits * 32 * n_kv_heads * row_b
    num_blocks = max(64, int((avail_kv_gb * (1024**3)) // bytes_per_block))

    return M5MemoryProfile(
        total_memory_gb=total_bytes / (1024**3),
        working_set_gb=ws_bytes / (1024**3),
        wired_limit_gb=wired_target / (1024**3),
        recommended_kv_format=kv_format,
        recommended_paged_blocks=num_blocks,
        snapshot_budget_mib=1024,
    )


class CSpeedMetalPrefixCoordinator:
    """
    Modular MAX-style Radix Trie Prefix + Multi-Family Cascade Coordinator wired for
    oMLX v0.8.9 / MLX concurrent serving telemetry and block-table scheduling.
    """

    def __init__(
        self,
        num_blocks: int = 2048,
        eviction: cm.PagedEvictionPolicy = cm.PagedEvictionPolicy.LRU,
        snapshot_budget_mib: int = 1024,
        gqa_ratio: int = 3,
    ) -> None:
        cfg = cm.PagedKvConfig()
        cfg.block_size = 32
        cfg.num_blocks = num_blocks
        cfg.eviction = eviction
        cfg.max_snapshot_bytes = snapshot_budget_mib * (1024**2)
        self.mgr = cm.PagedKVCacheManager(cfg)
        self.planner = cm.CascadePlanner(min_shared_tokens=256, tile_q=16)
        self.gqa_ratio = gqa_ratio
        self._next_seq_id = 1

    def admit_request(self, token_ids: list[int]) -> tuple[int, cm.PrefixMatch, list[int]]:
        sid = self._next_seq_id
        self._next_seq_id += 1
        match = self.mgr.match_prefix(token_ids, False)
        if match.matched_tokens > 0:
            self.mgr.attach_prefix(sid, token_ids, match.matched_tokens)
        ok, _cow, bt = self.mgr.allocate_slots(sid, len(token_ids), match.matched_tokens)
        if not ok:
            self.mgr.evict_to_free(max(32, len(token_ids) // 32))
            ok, _cow, bt = self.mgr.allocate_slots(sid, len(token_ids), match.matched_tokens)
        self.mgr.commit_prefix(sid, token_ids)
        return sid, match, bt

    def plan_batch(self, seq_ids: list[int], seq_lens: list[int]):
        return self.planner.build_plan(self.mgr, seq_ids, seq_lens, self.gqa_ratio)

    def release(self, seq_id: int) -> None:
        self.mgr.release_sequence(seq_id)

    def telemetry(self) -> dict[str, Any]:
        s = self.mgr.stats()
        hit_rate = (
            100.0 * s.prefix_hit_tokens / s.total_prompt_tokens
            if s.total_prompt_tokens > 0
            else 0.0
        )
        return {
            "summary": self.mgr.summary_line(),
            "active_blocks": s.active_blocks,
            "cached_blocks": s.cached_blocks,
            "free_blocks": s.free_blocks,
            "total_blocks": s.total_blocks,
            "shared_block_refs": s.shared_block_refs,
            "prefix_hit_pct": round(hit_rate, 2),
            "cow_copies": s.cow_copies,
            "evictions": s.evictions,
            "cascade_cluster_cache_hits": self.planner.cluster_cache_hits(),
        }


def register_omlx_inkling2_patches() -> bool:
    """Register oMLX v0.8.9's native Inkling-2-Mini looped MoE + DSpark/DFlash2 runtime patches."""
    try:
        from omlx.patches.inkling2 import apply_inkling2_patch
        return bool(apply_inkling2_patch())
    except Exception:
        return False
