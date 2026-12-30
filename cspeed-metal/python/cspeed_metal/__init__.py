"""
cspeed-metal: Apple M5 Metal 4 + Modular MAX Paged-KV + Multi-Family Cascade Attention Engine.

Synthesizes:
- Arindam's cspeed Blackwell CUDA innovations (Radix Trie PagedKVCacheManager, Multi-Family
  Shared-Prefix Cascade Attention, INT8/NVFP4-E2M1 Quantized KV, CoW Block Forking, Compact GPU
  Expert Tile Descriptors, Fused MoE Short-Conv Residual Finish)
- Apple M5 Metal 4 Neural Accelerators (MetalPerformancePrimitives matmul2d + simdgroup_matrix MMA)
- DeepSeek / DeepGEMM / DeepEP tile-centric block-scaled quantized matmuls & expert routing
- Modular MAX / Mojo parametric zero-copy unified memory architecture
- vLLM / oMLX v0.8.9 continuous batching + DSpark/DFlash2 speculative decoding
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from ._cspeed_metal import (
    CascadePlan,
    CascadePlanner,
    CopyOnWriteOp,
    GenerateOptions,
    Inkling2NativeEngine,
    KernelBenchResult,
    KvFormat,
    MetalDeviceCaps,
    MetalRuntime,
    NativeBenchStats,
    NativeStepStats,
    PagedEvictionPolicy,
    PagedKVCacheManager,
    PagedKvConfig,
    PagedKvStats,
    PrefixMatch,
    UnifiedBuffer,
    kv_row_bytes,
)

SHADER_DIR = str((Path(__file__).resolve().parent.parent.parent / "shaders").resolve())


def create_runtime(shader_dir: Optional[str] = None) -> MetalRuntime:
    """Create a MetalRuntime bound to the Apple Silicon GPU with all cspeed-metal shaders compiled."""
    return MetalRuntime(shader_dir or SHADER_DIR, "")


__all__ = [
    "SHADER_DIR",
    "create_runtime",
    "CascadePlan",
    "CascadePlanner",
    "CopyOnWriteOp",
    "GenerateOptions",
    "Inkling2NativeEngine",
    "KernelBenchResult",
    "KvFormat",
    "MetalDeviceCaps",
    "MetalRuntime",
    "NativeBenchStats",
    "NativeStepStats",
    "PagedEvictionPolicy",
    "PagedKVCacheManager",
    "PagedKvConfig",
    "PagedKvStats",
    "PrefixMatch",
    "UnifiedBuffer",
    "kv_row_bytes",
]
