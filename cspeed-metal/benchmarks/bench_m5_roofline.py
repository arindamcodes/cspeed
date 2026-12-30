"""
Apple M5 (applegpu_g17g) GPU Roofline Probe for cspeed-metal.

Benchmarks on real Apple M5 Metal 4 hardware:
  1. Multi-Family Shared-Prefix Cascade Paged Attention vs Non-Cascade Paged Attention
     vs Stock MLX SDPA at C = 1, 4, 8, 16, 32 (8,192 shared prefix + 256 tail,
     Inkling-2-Mini 24Q / 8KV / 128D geometry) across FP16, INT8, and NVFP4-E2M1 KV formats!
  2. Apple M5 Metal 4 MPP Neural Accelerator GEMM Roofline (`mpp::tensor_ops::matmul2d`)
     across FP16, W8A16 Block-Scaled, NVFP4-E2M1 W4A16, and Stock MLX matmul!
  3. DeepGEMM/cspeed GPU Expert Tile Scheduler + Fused Inkling-2 MoE Short-Conv Finish latency!
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import cspeed_metal as cm


def bench_cascade_roofline(rt: cm.MetalRuntime) -> None:
    print("\n" + "=" * 96)
    print("1. DECODE ATTENTION ROOFLINE (8,192 shared prefix + 256 unique tail, Inkling-2 24Q/8KV/128D)")
    print("=" * 96)
    n_heads, n_kv_heads, head_dim = 24, 8, 128
    gqa = n_heads // n_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    shared_prefix = 8192
    unique_tail = 256
    total_len = shared_prefix + unique_tail
    block_size = 32
    rng = np.random.default_rng(42)

    print(
        f"{'KV Format':<9} | {'C':>2} | {'Baseline (ms)':>13} | {'Cascade (ms)':>12} | "
        f"{'Speedup':>8} | {'Eff BW (GB/s)':>13} | {'KV Pool (MiB)':>13}"
    )
    print("-" * 96)

    for fmt in [cm.KvFormat.FP16, cm.KvFormat.INT8, cm.KvFormat.NVFP4]:
        row_b = cm.kv_row_bytes(fmt, head_dim)
        # Physical blocks needed: 256 shared prefix blocks + C * 8 unique tail blocks
        max_C = 32
        num_blocks = (shared_prefix // block_size) + max_C * (unique_tail // block_size) + 16
        pool_bytes = num_blocks * block_size * n_kv_heads * row_b
        k_pool = rt.alloc_unified(pool_bytes)
        v_pool = rt.alloc_unified(pool_bytes)

        # Fill pools with non-zero realistic data
        k_view = k_pool.as_numpy("uint8", [pool_bytes])
        v_view = v_pool.as_numpy("uint8", [pool_bytes])
        k_view[:] = rng.integers(1, 120, size=min(pool_bytes, 65536), dtype=np.uint8)[
            np.arange(pool_bytes) % min(pool_bytes, 65536)
        ]
        v_view[:] = k_view

        for C in [4, 8, 16, 32]:
            cfg = cm.PagedKvConfig()
            cfg.block_size = block_size
            cfg.num_blocks = num_blocks
            mgr = cm.PagedKVCacheManager(cfg)
            planner = cm.CascadePlanner(min_shared_tokens=256, tile_q=32)

            shared_toks = list(range(1000, 1000 + shared_prefix))
            seq_ids = list(range(1, C + 1))
            seq_lens = [total_len] * C
            for sid in seq_ids:
                toks = shared_toks + list(range(100000 + sid * 1000, 100000 + sid * 1000 + unique_tail))
                m = mgr.match_prefix(toks, False)
                if m.matched_tokens > 0:
                    mgr.attach_prefix(sid, toks, m.matched_tokens)
                mgr.allocate_slots(sid, len(toks), m.matched_tokens)
                mgr.commit_prefix(sid, toks)

            ng, plan, flat_bt, max_blks = planner.build_plan(mgr, seq_ids, seq_lens, gqa)
            assert ng == 1

            q_np = (rng.standard_normal((C, n_heads, head_dim)) * 0.25).astype(np.float16)
            q_b = rt.alloc_unified(q_np.nbytes); q_b.copy_from(q_np)
            bt_np = np.array(flat_bt, dtype=np.int32)
            bt_b = rt.alloc_unified(bt_np.nbytes); bt_b.copy_from(bt_np)
            out_b = rt.alloc_unified(q_np.nbytes)

            n_splits = 8 if C <= 8 else 4
            # Warmup
            for _ in range(3):
                rt.dispatch_baseline_paged_attention(
                    q_b, k_pool, v_pool, bt_b, plan, out_b,
                    n_heads, n_kv_heads, head_dim, fmt, C, max_blks, n_splits, scale, 0.0,
                )
                rt.dispatch_cascade_attention(
                    q_b, k_pool, v_pool, bt_b, plan, out_b,
                    n_heads, n_kv_heads, head_dim, fmt, C, max_blks, n_splits, scale, 0.0,
                )

            iters = 15
            base_ms = np.median([
                rt.dispatch_baseline_paged_attention(
                    q_b, k_pool, v_pool, bt_b, plan, out_b,
                    n_heads, n_kv_heads, head_dim, fmt, C, max_blks, n_splits, scale, 0.0,
                )
                for _ in range(iters)
            ])
            cas_ms = np.median([
                rt.dispatch_cascade_attention(
                    q_b, k_pool, v_pool, bt_b, plan, out_b,
                    n_heads, n_kv_heads, head_dim, fmt, C, max_blks, n_splits, scale, 0.0,
                )
                for _ in range(iters)
            ])

            # Logical KV bytes attended across all C users (if unshared) / cascade time = Effective BW!
            logical_kv_bytes = 2.0 * C * total_len * n_kv_heads * row_b
            eff_gbps = (logical_kv_bytes / (cas_ms * 1e-3)) / 1e9
            speedup = base_ms / max(cas_ms, 1e-6)
            pool_mib = (2.0 * pool_bytes) / (1024**2)
            print(
                f"{fmt.name:<9} | {C:>2} | {base_ms:>11.3f}ms | {cas_ms:>10.3f}ms | "
                f"{speedup:>7.2f}x | {eff_gbps:>11.1f}   | {pool_mib:>10.1f} MiB"
            )

    # Also compare Stock MLX SDPA on identical logical workload (C=16, 8448 keys, FP16)
    C = 16
    q_mx = mx.random.normal((C, n_heads, 1, head_dim)).astype(mx.float16)
    k_mx = mx.random.normal((C, n_kv_heads, total_len, head_dim)).astype(mx.float16)
    v_mx = mx.random.normal((C, n_kv_heads, total_len, head_dim)).astype(mx.float16)
    mx.eval(q_mx, k_mx, v_mx)
    for _ in range(3):
        y = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale)
        mx.eval(y)
    t0 = time.perf_counter()
    for _ in range(15):
        y = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale)
        mx.eval(y)
    mlx_ms = (time.perf_counter() - t0) * 1000.0 / 15.0
    print("-" * 96)
    print(f"Reference Stock MLX SDPA (FP16, unshared C=16 @ 8448 keys): {mlx_ms:.3f} ms (KV = {2*k_mx.nbytes/(1024**2):.1f} MiB)")


def bench_m5_neural_accelerator_gemm(rt: cm.MetalRuntime) -> None:
    print("\n" + "=" * 96)
    print("2. APPLE M5 METAL 4 NEURAL ACCELERATOR GEMM ROOFLINE (`mpp::tensor_ops::matmul2d`)")
    print("=" * 96)
    rng = np.random.default_rng(2026)

    for (M, N, K) in [(1024, 2304, 2304), (2048, 4096, 4096)]:
        print(f"\n  Shape: M={M}, N={N}, K={K}  (FLOPs = {2*M*N*K/1e9:.1f} GFLOPs)")
        A_fp16 = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
        B_fp16 = (rng.standard_normal((K, N)) * 0.1).astype(np.float16)
        B_i8 = rng.integers(-64, 64, size=(K, N), dtype=np.int8)
        sc8 = np.full((K // 32, N), 0.02, dtype=np.float16)
        B_q4 = rng.integers(0, 255, size=(N, K // 2), dtype=np.uint8)
        sc4 = np.full((N, K // 16), 0.02, dtype=np.float16)

        A_b = rt.alloc_unified(A_fp16.nbytes); A_b.copy_from(A_fp16)
        B16_b = rt.alloc_unified(B_fp16.nbytes); B16_b.copy_from(B_fp16)
        B8_b = rt.alloc_unified(B_i8.nbytes); B8_b.copy_from(B_i8)
        S8_b = rt.alloc_unified(sc8.nbytes); S8_b.copy_from(sc8)
        B4_b = rt.alloc_unified(B_q4.nbytes); B4_b.copy_from(B_q4)
        S4_b = rt.alloc_unified(sc4.nbytes); S4_b.copy_from(sc4)
        C_b = rt.alloc_unified(M * N * 4)

        for bits, B_buf, S_buf, gs in [
            (16, B16_b, S8_b, 32),
            (8, B8_b, S8_b, 32),
            (4, B4_b, S4_b, 16),
        ]:
            r = rt.dispatch_m5_gemm(A_b, B_buf, S_buf, C_b, M, N, K, bits, gs, warmup=5, iters=20)
            print(
                f"    {r.backend:<58s}: {r.gpu_ms:6.3f} ms | {r.achieved_tflops:6.2f} TFLOPS | {r.achieved_gbps:6.1f} GB/s"
            )

        # MLX native matmul reference on same M5 GPU
        Am = mx.array(A_fp16)
        Bm = mx.array(B_fp16)
        mx.eval(Am, Bm)
        for _ in range(5):
            Cm = Am @ Bm
            mx.eval(Cm)
        t0 = time.perf_counter()
        for _ in range(20):
            Cm = Am @ Bm
            mx.eval(Cm)
        mlx_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        mlx_tf = (2.0 * M * N * K / (mlx_ms * 1e-3)) * 1e-12
        print(f"    {'MLX native mx.matmul (FP16)':<58s}: {mlx_ms:6.3f} ms | {mlx_tf:6.2f} TFLOPS")


def main() -> None:
    rt = cm.create_runtime()
    c = rt.caps()
    print(f"cspeed-metal Roofline Probe | {c.name} ({c.architecture}) | Metal 4={c.supports_metal4} | MPP={c.supports_mpp_matmul}")
    bench_cascade_roofline(rt)
    bench_m5_neural_accelerator_gemm(rt)


if __name__ == "__main__":
    main()
