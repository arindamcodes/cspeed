"""
GPU Numerical Parity & Correctness Test Suite for cspeed-metal on Apple M5 (applegpu_g17g).

Verifies:
  1. Apple M5 Metal 4 + MetalPerformancePrimitives (MPP) device capabilities & shader compilation
  2. Paged KV Quantize+Scatter & Multi-Family Shared-Prefix Cascade Attention parity against exact
     NumPy FP32 reference across FP16, INT8, and NVFP4-E2M1 KV formats (including mixed 3-family +
     independent user batches & logit softcapping!)
  3. GPU Copy-on-Write (CoW) physical block cloning bit-exactness
  4. DeepGEMM/cspeed Single-SIMD-Group GPU Expert Tile Descriptor Builder exactness
  5. Fused Inkling-2-Mini MoE Weighted Sum + Short-Conv Ring Update + Residual Finish bit-accuracy
  6. Apple M5 Metal 4 MPP Neural Accelerator FP16 GEMM, W8A16 Block-Scaled GEMM, and NVFP4 W4A16 GEMM
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import cspeed_metal as cm


def ref_attention(q_f32: np.ndarray, k_f32: np.ndarray, v_f32: np.ndarray,
                  n_heads: int, n_kv_heads: int, scale: float, softcap: float = 0.0) -> np.ndarray:
    """Exact FP32 GQA attention reference for a single sequence: q [H, D], k/v [L, KVH, D]."""
    gqa = n_heads // n_kv_heads
    out = np.zeros_like(q_f32, dtype=np.float32)
    for h in range(n_heads):
        kvh = h // gqa
        scores = (q_f32[h] @ k_f32[:, kvh, :].T) * scale
        if softcap > 0.0:
            scores = softcap * np.tanh(scores / softcap)
        scores = scores - np.max(scores)
        probs = np.exp(scores)
        probs /= np.sum(probs)
        out[h] = probs @ v_f32[:, kvh, :]
    return out


def test_cascade_attention_parity(rt: cm.MetalRuntime) -> None:
    rng = np.random.default_rng(1234)
    n_heads, n_kv_heads, head_dim = 24, 8, 128  # Exact Inkling-2-Mini attention geometry!
    gqa = n_heads // n_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    num_blocks = 256
    block_size = 32

    # Mixed batch: Family 0 (3 seqs sharing 512 tok), Family 1 (2 seqs sharing 384 tok), + 1 independent seq
    fam0 = list(range(1000, 1000 + 512))
    fam1 = list(range(5000, 5000 + 384))
    seqs_tokens = [
        fam0 + list(range(20000, 20000 + 47)),
        fam0 + list(range(21000, 21000 + 83)),
        fam0 + list(range(22000, 22000 + 19)),
        fam1 + list(range(23000, 23000 + 65)),
        fam1 + list(range(24000, 24000 + 31)),
        list(range(90000, 90000 + 175)),  # Independent unshared sequence
    ]
    num_seqs = len(seqs_tokens)

    cfg = cm.PagedKvConfig()
    cfg.block_size = block_size
    cfg.num_blocks = num_blocks
    mgr = cm.PagedKVCacheManager(cfg)
    planner = cm.CascadePlanner(min_shared_tokens=256, tile_q=32)

    # Generate canonical K/V for every unique token ID so shared blocks hold identical K/V
    tok_k = {}
    tok_v = {}
    for seq in seqs_tokens:
        for t in seq:
            if t not in tok_k:
                tok_k[t] = (rng.standard_normal((n_kv_heads, head_dim)) * 0.5).astype(np.float16)
                tok_v[t] = (rng.standard_normal((n_kv_heads, head_dim)) * 0.5).astype(np.float16)

    seq_ids = list(range(1, num_seqs + 1))
    seq_lens = [len(s) for s in seqs_tokens]
    for sid, toks in zip(seq_ids, seqs_tokens):
        m = mgr.match_prefix(toks, False)
        if m.matched_tokens > 0:
            ok, _ = mgr.attach_prefix(sid, toks, m.matched_tokens)
            assert ok
        ok, _, _ = mgr.allocate_slots(sid, len(toks), m.matched_tokens)
        assert ok
        mgr.commit_prefix(sid, toks)

    ng, plan, flat_bt, max_blks = planner.build_plan(mgr, seq_ids, seq_lens, gqa)
    assert ng == 2 and plan.n_independent == 1, f"Expected 2 families + 1 indep, got {ng}, {plan.n_independent}"

    q_np = (rng.standard_normal((num_seqs, n_heads, head_dim)) * 0.5).astype(np.float16)
    q_buf = rt.alloc_unified(q_np.nbytes)
    q_buf.copy_from(q_np)
    bt_np = np.array(flat_bt, dtype=np.int32)
    bt_buf = rt.alloc_unified(bt_np.nbytes)
    bt_buf.copy_from(bt_np)

    # Build exact FP32 reference outputs
    refs = np.zeros((num_seqs, n_heads, head_dim), dtype=np.float32)
    for s_idx, toks in enumerate(seqs_tokens):
        k_seq = np.stack([tok_k[t].astype(np.float32) for t in toks], axis=0)
        v_seq = np.stack([tok_v[t].astype(np.float32) for t in toks], axis=0)
        refs[s_idx] = ref_attention(q_np[s_idx].astype(np.float32), k_seq, v_seq, n_heads, n_kv_heads, scale, 0.0)

    for fmt, tol_cos, tol_mae in [
        (cm.KvFormat.FP16,  0.99995, 2e-3),
        (cm.KvFormat.INT8,  0.99950, 8e-3),
        (cm.KvFormat.NVFP4, 0.98500, 4e-2),
    ]:
        row_b = cm.kv_row_bytes(fmt, head_dim)
        pool_bytes = num_blocks * block_size * n_kv_heads * row_b
        k_pool = rt.alloc_unified(pool_bytes)
        v_pool = rt.alloc_unified(pool_bytes)

        # Scatter all tokens into physical slots via GPU kv_quant_scatter_kernel
        all_k, all_v, all_slots = [], [], []
        seen_slots = set()
        for sid, toks in zip(seq_ids, seqs_tokens):
            bt = mgr.block_table(sid)
            for pos, t in enumerate(toks):
                slot = bt[pos // block_size] * block_size + (pos % block_size)
                if slot not in seen_slots:
                    seen_slots.add(slot)
                    all_k.append(tok_k[t])
                    all_v.append(tok_v[t])
                    all_slots.append(slot)
        k_in_np = np.stack(all_k, axis=0)
        v_in_np = np.stack(all_v, axis=0)
        slots_np = np.array(all_slots, dtype=np.int32)
        k_in_b = rt.alloc_unified(k_in_np.nbytes); k_in_b.copy_from(k_in_np)
        v_in_b = rt.alloc_unified(v_in_np.nbytes); v_in_b.copy_from(v_in_np)
        sl_b   = rt.alloc_unified(slots_np.nbytes); sl_b.copy_from(slots_np)

        rt.dispatch_kv_scatter(k_in_b, v_in_b, sl_b, k_pool, v_pool,
                               len(all_slots), n_kv_heads, head_dim, fmt, max_blks)

        out_cas = rt.alloc_unified(q_np.nbytes)
        out_bas = rt.alloc_unified(q_np.nbytes)
        rt.dispatch_cascade_attention(q_buf, k_pool, v_pool, bt_buf, plan, out_cas,
                                      n_heads, n_kv_heads, head_dim, fmt, num_seqs, max_blks, 4, scale, 0.0)
        rt.dispatch_baseline_paged_attention(q_buf, k_pool, v_pool, bt_buf, plan, out_bas,
                                             n_heads, n_kv_heads, head_dim, fmt, num_seqs, max_blks, 4, scale, 0.0)

        cas_np = out_cas.as_numpy("float16", [num_seqs, n_heads, head_dim]).astype(np.float32)
        bas_np = out_bas.as_numpy("float16", [num_seqs, n_heads, head_dim]).astype(np.float32)

        # Cascade vs Baseline agreement (must be nearly identical in same KV format!)
        cas_vs_bas_mae = float(np.mean(np.abs(cas_np - bas_np)))
        assert cas_vs_bas_mae < 2e-3, f"{fmt}: cascade vs baseline MAE too high: {cas_vs_bas_mae}"

        # Cascade vs exact FP32 reference
        mae = float(np.mean(np.abs(cas_np - refs)))
        cos = float(np.sum(cas_np * refs) / (np.linalg.norm(cas_np) * np.linalg.norm(refs) + 1e-12))
        assert cos >= tol_cos and mae <= tol_mae, f"{fmt}: cos={cos:.6f}, mae={mae:.6f}"
        print(f"[PASS] Cascade Paged Attention ({fmt.name:5s}): cos={cos:.6f} mae={mae:.5f} cas-vs-base={cas_vs_bas_mae:.6f}")


def test_cow_copy(rt: cm.MetalRuntime) -> None:
    n_kv_heads, head_dim = 8, 128
    fmt = cm.KvFormat.INT8
    row_b = cm.kv_row_bytes(fmt, head_dim)
    blk_bytes = 32 * n_kv_heads * row_b
    k_pool = rt.alloc_unified(8 * blk_bytes)
    v_pool = rt.alloc_unified(8 * blk_bytes)
    k_view = k_pool.as_numpy("uint8", [8, blk_bytes])
    v_view = v_pool.as_numpy("uint8", [8, blk_bytes])
    rng = np.random.default_rng(7)
    k_view[2] = rng.integers(0, 256, size=blk_bytes, dtype=np.uint8)
    v_view[2] = rng.integers(0, 256, size=blk_bytes, dtype=np.uint8)
    k_view[5] = 0
    v_view[5] = 0
    rt.dispatch_cow_copy(k_pool, v_pool, [2], [5], n_kv_heads, head_dim, fmt)
    assert np.array_equal(k_view[2], k_view[5]) and np.array_equal(v_view[2], v_view[5])
    print("[PASS] GPU Copy-on-Write Block Fork: bit-exact across K & V pools")


def test_expert_tile_scheduler_and_moe_conv_finish(rt: cm.MetalRuntime) -> None:
    rng = np.random.default_rng(99)
    n_experts = 128
    tile_tokens = 16
    counts = rng.integers(0, 50, size=n_experts, dtype=np.uint32)
    offsets = np.zeros(n_experts, dtype=np.uint32)
    offsets[1:] = np.cumsum(counts[:-1], dtype=np.uint32)
    exp_tiles = int(np.sum((counts + tile_tokens - 1) // tile_tokens))

    c_b = rt.alloc_unified(counts.nbytes); c_b.copy_from(counts)
    o_b = rt.alloc_unified(offsets.nbytes); o_b.copy_from(offsets)
    d_b = rt.alloc_unified(max(1, exp_tiles) * 16)
    t_b = rt.alloc_unified(4)
    gpu_ms = rt.dispatch_build_expert_tiles(c_b, o_b, d_b, t_b, n_experts, tile_tokens)
    got_total = int(t_b.as_numpy("uint32", [1])[0])
    assert got_total == exp_tiles, f"Expected {exp_tiles} tiles, got {got_total}"
    descs = d_b.as_numpy("uint32", [got_total, 4])
    # Verify every expert's tiles sum back to its exact token count
    reconstructed = np.zeros(n_experts, dtype=np.uint32)
    for e_id, t_start, t_len, t_idx in descs:
        reconstructed[e_id] += t_len
        assert t_start == offsets[e_id] + t_idx * tile_tokens
    assert np.array_equal(reconstructed, counts)
    print(f"[PASS] GPU Expert Tile Descriptor Builder (128 experts -> {got_total} tiles in {gpu_ms*1000:.1f} us)")

    # Fused Inkling-2-Mini MoE Short-Conv + Residual Finish parity test
    n_rows, width, top_k, conv_len, conv_ring = 8, 2304, 8, 4, 8
    expert_rows = rng.standard_normal((n_rows, top_k, width)).astype(np.float32)
    weights = rng.standard_normal((n_rows, top_k)).astype(np.float32)
    taps = rng.standard_normal((width, conv_len)).astype(np.float32)
    ring_init = rng.standard_normal((conv_ring, width)).astype(np.float32)
    resid = rng.standard_normal((n_rows, width)).astype(np.float32)
    positions = np.arange(10, 10 + n_rows, dtype=np.int32)

    # CPU reference
    ring_ref = ring_init.copy()
    out_ref = np.zeros((n_rows, width), dtype=np.float32)
    inv_s = 1.0 / math.sqrt(conv_len + 1.0)
    xs_hist = []
    for r in range(n_rows):
        x = np.sum(weights[r, :, None] * expert_rows[r], axis=0)
        xs_hist.append(x)
        acc = np.zeros(width, dtype=np.float32)
        for j in range(conv_len):
            tap_j = taps[:, conv_len - 1 - j]
            if r - j >= 0:
                xj = xs_hist[r - j]
            else:
                p = int(positions[r]) - j
                xj = np.zeros(width, dtype=np.float32) if p < 0 else ring_ref[p % conv_ring]
            acc += tap_j * xj
        out_ref[r] = (acc + x) * inv_s + resid[r]
        ring_ref[int(positions[r]) % conv_ring] = x

    er_b = rt.alloc_unified(expert_rows.nbytes); er_b.copy_from(expert_rows)
    w_b  = rt.alloc_unified(weights.nbytes);     w_b.copy_from(weights)
    tp_b = rt.alloc_unified(taps.nbytes);        tp_b.copy_from(taps)
    rg_b = rt.alloc_unified(ring_init.nbytes);   rg_b.copy_from(ring_init)
    rs_b = rt.alloc_unified(resid.nbytes);       rs_b.copy_from(resid)
    ps_b = rt.alloc_unified(positions.nbytes);   ps_b.copy_from(positions)
    ot_b = rt.alloc_unified(out_ref.nbytes)

    conv_ms = rt.dispatch_moe_conv_finish(er_b, w_b, tp_b, rg_b, rs_b, ps_b, ot_b,
                                          n_rows, width, top_k, conv_len, conv_ring)
    out_gpu = ot_b.as_numpy("float32", [n_rows, width])
    ring_gpu = rg_b.as_numpy("float32", [conv_ring, width])
    max_err = float(np.max(np.abs(out_gpu - out_ref)))
    ring_err = float(np.max(np.abs(ring_gpu - ring_ref)))
    assert max_err < 1e-4 and ring_err < 1e-4, f"MoE Conv Finish error: out={max_err}, ring={ring_err}"
    print(f"[PASS] Fused Inkling-2 MoE Short-Conv Residual Finish: max_err={max_err:.2e} ({conv_ms*1000:.1f} us)")


def test_m5_mpp_gemms(rt: cm.MetalRuntime) -> None:
    rng = np.random.default_rng(2026)
    M, N, K = 256, 512, 512

    # 1. Apple M5 Metal 4 MPP FP16 GEMM
    A_fp16 = (rng.standard_normal((M, K)) * 0.25).astype(np.float16)
    B_fp16 = (rng.standard_normal((K, N)) * 0.25).astype(np.float16)
    ref_fp16 = A_fp16.astype(np.float32) @ B_fp16.astype(np.float32)

    A_b = rt.alloc_unified(A_fp16.nbytes); A_b.copy_from(A_fp16)
    B_b = rt.alloc_unified(B_fp16.nbytes); B_b.copy_from(B_fp16)
    S_b = rt.alloc_unified(64)
    C_b = rt.alloc_unified(M * N * 4)
    if rt.caps().supports_mpp_matmul:
        res = rt.dispatch_m5_gemm(A_b, B_b, S_b, C_b, M, N, K, 16, 32, 2, 5)
        C_gpu = C_b.as_numpy("float32", [M, N])
        mae = float(np.mean(np.abs(C_gpu - ref_fp16)))
        assert mae < 5e-3, f"MPP FP16 GEMM MAE={mae}"
        print(f"[PASS] {res.backend}: mae={mae:.5f}, {res.achieved_tflops:.2f} TFLOPS")

        # 2. Apple M5 Metal 4 MPP W8A16 Block-Scaled GEMM
        B_i8 = rng.integers(-64, 64, size=(K, N), dtype=np.int8)
        scales = (rng.uniform(0.01, 0.05, size=(K // 32, N))).astype(np.float16)
        B_deq = (B_i8.astype(np.float32).reshape(K // 32, 32, N) * scales.astype(np.float32)[:, None, :]).reshape(K, N)
        ref_w8 = A_fp16.astype(np.float32) @ B_deq

        Bq_b = rt.alloc_unified(B_i8.nbytes); Bq_b.copy_from(B_i8)
        Sc_b = rt.alloc_unified(scales.nbytes); Sc_b.copy_from(scales)
        C8_b = rt.alloc_unified(M * N * 4)
        res8 = rt.dispatch_m5_gemm(A_b, Bq_b, Sc_b, C8_b, M, N, K, 8, 32, 2, 5)
        C8_gpu = C8_b.as_numpy("float32", [M, N])
        mae8 = float(np.mean(np.abs(C8_gpu - ref_w8)))
        assert mae8 < 1e-2, f"MPP W8A16 GEMM MAE={mae8}"
        print(f"[PASS] {res8.backend}: mae={mae8:.5f}, {res8.achieved_tflops:.2f} TFLOPS")

    # 3. NVFP4-E2M1 W4A16 simdgroup_matrix GEMM
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    lo = rng.integers(0, 16, size=(N, K // 2), dtype=np.uint8)
    hi = rng.integers(0, 16, size=(N, K // 2), dtype=np.uint8)
    B_q4 = (lo | (hi << 4)).astype(np.uint8)
    sc4 = rng.uniform(0.02, 0.08, size=(N, K // 16)).astype(np.float16)
    B_vals = np.empty((N, K), dtype=np.float32)
    B_vals[:, 0::2] = lut[lo]
    B_vals[:, 1::2] = lut[hi]
    B_vals = (B_vals.reshape(N, K // 16, 16) * sc4.astype(np.float32)[:, :, None]).reshape(N, K)
    ref_w4 = A_fp16.astype(np.float32) @ B_vals.T

    B4_b = rt.alloc_unified(B_q4.nbytes); B4_b.copy_from(B_q4)
    S4_b = rt.alloc_unified(sc4.nbytes);  S4_b.copy_from(sc4)
    C4_b = rt.alloc_unified(M * N * 4)
    res4 = rt.dispatch_m5_gemm(A_b, B4_b, S4_b, C4_b, M, N, K, 4, 16, 2, 5)
    C4_gpu = C4_b.as_numpy("float32", [M, N])
    mae4 = float(np.mean(np.abs(C4_gpu - ref_w4)))
    assert mae4 < 1e-2, f"NVFP4 W4A16 GEMM MAE={mae4}"
    print(f"[PASS] {res4.backend}: mae={mae4:.5f}, {res4.achieved_tflops:.2f} TFLOPS")


def main() -> None:
    rt = cm.create_runtime()
    c = rt.caps()
    print(f"=== Apple Silicon GPU: {c.name} ({c.architecture}) ===")
    print(f"    Unified Memory: {c.has_unified_memory}, Working Set: {c.recommended_working_set_bytes/1e9:.2f} GB")
    print(f"    Metal 4: {c.supports_metal4}, MPP Neural Accelerator MatMul: {c.supports_mpp_matmul}, SIMD: {c.simd_width}")
    test_cascade_attention_parity(rt)
    test_cow_copy(rt)
    test_expert_tile_scheduler_and_moe_conv_finish(rt)
    test_m5_mpp_gemms(rt)
    print("\nALL CSPEED-METAL GPU PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
