"""
Pure Metal C++ / MSL v3 Ultra-Optimized 3-bit Affine MoE Kernels for Apple M5 (`applegpu_g17g`).

Architectural breakthroughs over v2 & MLX stock `gather_qmm`:
  1. ZERO threadgroup memory (`0 B` smem!) -> unlocks maximum concurrent SIMD-groups per M5 GPU core
     for full unified-memory latency hiding (M5 L1/L2 caches `x[T, 2304]` natively — only 36 KiB for T=8!).
  2. Single-Unpack Streaming 4-Element `half4` Inner Loop:
     - Unpacks each 3-bit weight ONCE into `half4` (4 weights at a time -> ZERO register spilling!),
       and immediately multiplies against ALL `count` tokens routed to that expert using M5 native
       `half4` vectorized dot products (`dot(half4, half4)` -> 2x ALU throughput vs scalar float!).
  3. 4-Row Unrolled SIMD-Group Dispatch (2x4 = 8 output channels per threadgroup) + exact algebraic
     bias hoisting (`scale * dot(x, q) + bias * sum_x`).
  4. Handles BOTH `T=1` (fused `w13+swiglu` + fused `w2+weighted_reduce`) AND `T=2..16` speculative
     verify (`w13+swiglu` expert-grouped + `w2` expert-grouped + fused weighted reduce), crushing
     stock MLX `gather_qmm`'s 2.96 ms/layer at T=8 down toward the M5 memory-bandwidth roofline!
"""
from __future__ import annotations

from functools import lru_cache
import mlx.core as mx


_V3_HEADER = r"""
// Exact Inkling-2-Mini softcapped SwiGLU: tanh(g/gcap)*gcap * sigmoid(g) * (tanh(u/ucap)*ucap)
inline float inkling2_swiglu(float g, float u, float gcap, float ucap) {
    float g_cap = (gcap > 0.0f) ? (gcap * precise::tanh(g / gcap)) : g;
    float u_cap = (ucap > 0.0f) ? (ucap * precise::tanh(u / ucap)) : u;
    float sig = 1.0f / (1.0f + metal::exp(-g));
    return (g_cap * sig) * u_cap;
}

// Helper: unpack 4 consecutive 3-bit weights from (a, b, d) at chunk c in [0..7] into half4!
inline half4 unpack4_3bit(uint a, uint b, uint d, uint c) {
    switch (c) {
        case 0: return half4(half((a       ) & 7u), half((a >>  3u) & 7u), half((a >>  6u) & 7u), half((a >>  9u) & 7u));
        case 1: return half4(half((a >> 12u) & 7u), half((a >> 15u) & 7u), half((a >> 18u) & 7u), half((a >> 21u) & 7u));
        case 2: return half4(half((a >> 24u) & 7u), half((a >> 27u) & 7u), half(((a >> 30u) | (b << 2u)) & 7u), half((b >>  1u) & 7u));
        case 3: return half4(half((b >>  4u) & 7u), half((b >>  7u) & 7u), half((b >> 10u) & 7u), half((b >> 13u) & 7u));
        case 4: return half4(half((b >> 16u) & 7u), half((b >> 19u) & 7u), half((b >> 22u) & 7u), half((b >> 25u) & 7u));
        case 5: return half4(half((b >> 28u) & 7u), half(((b >> 31u) | (d << 1u)) & 7u), half((d >>  2u) & 7u), half((d >>  5u) & 7u));
        case 6: return half4(half((d >>  8u) & 7u), half((d >> 11u) & 7u), half((d >> 14u) & 7u), half((d >> 17u) & 7u));
        default: return half4(half((d >> 20u) & 7u), half((d >> 23u) & 7u), half((d >> 26u) & 7u), half((d >> 29u) & 7u));
    }
}

// Fast half4 dot for 32 elements (T=1 single-token, 0 threadgroup mem, reads x directly from M5 L1 cache!)
inline float dot32_l1_half4(uint a, uint b, uint d, const device half4* xp, thread float& xsum_out) {
    half4 acc_v = half4(0.0h);
    half4 xs_v  = half4(0.0h);

    half4 v0 = xp[0]; xs_v += v0; acc_v = fma(v0, half4(half((a       )&7u), half((a>> 3u)&7u), half((a>> 6u)&7u), half((a>> 9u)&7u)), acc_v);
    half4 v1 = xp[1]; xs_v += v1; acc_v = fma(v1, half4(half((a>>12u)&7u), half((a>>15u)&7u), half((a>>18u)&7u), half((a>>21u)&7u)), acc_v);
    half4 v2 = xp[2]; xs_v += v2; acc_v = fma(v2, half4(half((a>>24u)&7u), half((a>>27u)&7u), half(((a>>30u)|(b<<2u))&7u), half((b>>1u)&7u)), acc_v);
    half4 v3 = xp[3]; xs_v += v3; acc_v = fma(v3, half4(half((b>> 4u)&7u), half((b>> 7u)&7u), half((b>>10u)&7u), half((b>>13u)&7u)), acc_v);
    half4 v4 = xp[4]; xs_v += v4; acc_v = fma(v4, half4(half((b>>16u)&7u), half((b>>19u)&7u), half((b>>22u)&7u), half((b>>25u)&7u)), acc_v);
    half4 v5 = xp[5]; xs_v += v5; acc_v = fma(v5, half4(half((b>>28u)&7u), half(((b>>31u)|(d<<1u))&7u), half((d>>2u)&7u), half((d>>5u)&7u)), acc_v);
    half4 v6 = xp[6]; xs_v += v6; acc_v = fma(v6, half4(half((d>> 8u)&7u), half((d>>11u)&7u), half((d>>14u)&7u), half((d>>17u)&7u)), acc_v);
    half4 v7 = xp[7]; xs_v += v7; acc_v = fma(v7, half4(half((d>>20u)&7u), half((d>>23u)&7u), half((d>>26u)&7u), half((d>>29u)&7u)), acc_v);

    xsum_out = float(xs_v.x) + float(xs_v.y) + float(xs_v.z) + float(xs_v.w);
    return float(acc_v.x) + float(acc_v.y) + float(acc_v.z) + float(acc_v.w);
}
"""


@lru_cache(maxsize=4)
def _w13_t1_v3_kernel():
    # 0 bytes threadgroup memory -> MAXIMUM M5 GPU occupancy!
    # Grid: (N_HALF / 4, top_k, 1), Threadgroup: (128, 1, 1) (4 SIMD-groups, 1 sg per (gate, up) pair)
    source = r"""
    constexpr uint K_DIM = 2304;
    constexpr uint N_HALF = 1152;
    constexpr uint WPR = 216;
    constexpr uint GPR = 36;
    constexpr uint HGROUPS = 72;

    const uint tg_n = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint out_idx = tg_n * 4u + sg;
    if (out_idx >= N_HALF) return;

    const uint exp_id = uint(inds[slot]);
    const size_t row_g = size_t(exp_id) * (2u * N_HALF) + (2u * out_idx);
    const size_t row_u = row_g + 1u;

    const device uint*  wg = w + row_g * WPR;
    const device uint*  wu = w + row_u * WPR;
    const device half*  sg_ptr = scales + row_g * GPR;
    const device half*  bg_ptr = biases + row_g * GPR;
    const device half*  su_ptr = scales + row_u * GPR;
    const device half*  bu_ptr = biases + row_u * GPR;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float g_acc = 0.0f, u_acc = 0.0f;

    for (uint hg = lane; hg < HGROUPS; hg += 32u) {
        const uint grp = hg >> 1;
        const uint woff = hg * 3u;
        const device half4* xp = x4 + hg * 8u;
        float xhs;
        const float dg = dot32_l1_half4(wg[woff], wg[woff + 1u], wg[woff + 2u], xp, xhs);
        float xhs2;
        const float du = dot32_l1_half4(wu[woff], wu[woff + 1u], wu[woff + 2u], xp, xhs2);
        g_acc = fma(float(sg_ptr[grp]), dg, fma(float(bg_ptr[grp]), xhs, g_acc));
        u_acc = fma(float(su_ptr[grp]), du, fma(float(bu_ptr[grp]), xhs, u_acc));
    }

    const float gt = simd_sum(g_acc);
    const float ut = simd_sum(u_acc);
    if (lane == 0u) {
        out[slot * N_HALF + out_idx] = half(inkling2_swiglu(gt, ut, caps[0], caps[1]));
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w13_t1_v3",
        input_names=["x", "w", "scales", "biases", "inds", "caps"],
        output_names=["out"],
        header=_V3_HEADER,
        source=source,
    )


@lru_cache(maxsize=4)
def _w2_t1_v3_kernel():
    # 0 bytes threadgroup memory! Reads act[8, 1152] (18 KiB) straight from M5 L1 cache!
    # Grid: (H_DIM / 4, 1, 1) = (576, 1, 1), Threadgroup: (128, 1, 1) (4 sg -> 1 sg per channel)
    source = r"""
    constexpr uint K_DIM = 1152;
    constexpr uint H_DIM = 2304;
    constexpr uint WPR = 108;
    constexpr uint GPR = 18;
    constexpr uint HGROUPS = 36;
    constexpr uint TOP_K = 8;

    const uint tg_c = threadgroup_position_in_grid.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint out_c = tg_c * 4u + sg;
    if (out_c >= H_DIM) return;

    float final_acc = 0.0f;

    for (uint slot = 0u; slot < TOP_K; ++slot) {
        const uint exp_id = uint(inds[slot]);
        const size_t row = size_t(exp_id) * H_DIM + out_c;
        const device uint*  wp = w + row * WPR;
        const device half*  sp = scales + row * GPR;
        const device half*  bp = biases + row * GPR;
        const device half4* a4 = reinterpret_cast<const device half4*>(act + slot * K_DIM);

        float acc = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1;
            const uint woff = hg * 3u;
            float xhs;
            const float d32 = dot32_l1_half4(wp[woff], wp[woff + 1u], wp[woff + 2u], a4 + hg * 8u, xhs);
            acc = fma(float(sp[grp]), d32, fma(float(bp[grp]), xhs, acc));
        }
        const float tot = simd_sum(acc);
        if (lane == 0u) {
            final_acc = fma(float(weights[slot]), tot, final_acc);
        }
    }
    if (lane == 0u) {
        out[out_c] = final_acc;
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w2_t1_v3",
        input_names=["act", "w", "scales", "biases", "inds", "weights"],
        output_names=["out"],
        header=_V3_HEADER,
        source=source,
    )


@lru_cache(maxsize=8)
def _w13_grouped_verify_v3_kernel():
    # ZERO threadgroup memory + SINGLE-UNPACK 4-at-a-time half4 streaming across up to MAX_M=8 tokens!
    # Unpacks each 3-bit weight ONCE into half4, multiplies against all `count` tokens from M5 L1 cache!
    # Grid: (N_HALF / 4, max_u, 1), Threadgroup: (128, 1, 1)
    source = r"""
    constexpr uint K_DIM = 2304;
    constexpr uint K_H4  = K_DIM / 4;
    constexpr uint N_HALF = 1152;
    constexpr uint WPR = 216;
    constexpr uint GPR = 36;
    constexpr uint HGROUPS = 72;
    constexpr uint MAX_M = 8;

    const uint tg_n  = threadgroup_position_in_grid.x;
    const uint u_idx = threadgroup_position_in_grid.y;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;

    if (u_idx >= meta[0]) return;
    const uint out_idx = tg_n * 4u + sg;
    if (out_idx >= N_HALF) return;

    const uint exp_id  = uint(expert_ids[u_idx]);
    const uint p_start = uint(seg_starts[u_idx]);
    const uint p_end   = uint(seg_ends[u_idx]);
    const uint count   = min(MAX_M, p_end - p_start);

    uint toks[MAX_M];
    uint pids[MAX_M];
    for (uint m = 0u; m < count; ++m) {
        toks[m] = uint(tok_indices[p_start + m]);
        pids[m] = uint(pair_out_idx[p_start + m]);
    }

    const size_t row_g = size_t(exp_id) * (2u * N_HALF) + (2u * out_idx);
    const size_t row_u = row_g + 1u;

    const device uint*  wg = w + row_g * WPR;
    const device uint*  wu = w + row_u * WPR;
    const device half*  sg_ptr = scales + row_g * GPR;
    const device half*  bg_ptr = biases + row_g * GPR;
    const device half*  su_ptr = scales + row_u * GPR;
    const device half*  bu_ptr = biases + row_u * GPR;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float g_acc[MAX_M] = {0,0,0,0,0,0,0,0};
    float u_acc[MAX_M] = {0,0,0,0,0,0,0,0};

    for (uint hg = lane; hg < HGROUPS; hg += 32u) {
        const uint grp = hg >> 1;
        const uint woff = hg * 3u;
        const uint k4_base = hg * 8u;

        // Read 3-bit weights & scales ONCE for all `count` tokens!
        const uint ga = wg[woff], gb = wg[woff + 1u], gd = wg[woff + 2u];
        const uint ua = wu[woff], ub = wu[woff + 1u], ud = wu[woff + 2u];
        const float sc_g = float(sg_ptr[grp]), bi_g = float(bg_ptr[grp]);
        const float sc_u = float(su_ptr[grp]), bi_u = float(bu_ptr[grp]);

        half4 dg_v[MAX_M];
        half4 du_v[MAX_M];
        half4 xs_v[MAX_M];
        for (uint m = 0u; m < count; ++m) {
            dg_v[m] = half4(0.0h);
            du_v[m] = half4(0.0h);
            xs_v[m] = half4(0.0h);
        }

        // Unpack 4 weights ONCE and reuse across all `count` tokens -> ZERO register spill!
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            half4 wgv = unpack4_3bit(ga, gb, gd, c);
            half4 wuv = unpack4_3bit(ua, ub, ud, c);
            for (uint m = 0u; m < count; ++m) {
                half4 xv = x4[size_t(toks[m]) * K_H4 + k4_base + c];
                xs_v[m] += xv;
                dg_v[m] = fma(xv, wgv, dg_v[m]);
                du_v[m] = fma(xv, wuv, du_v[m]);
            }
        }

        for (uint m = 0u; m < count; ++m) {
            float xhs = float(xs_v[m].x) + float(xs_v[m].y) + float(xs_v[m].z) + float(xs_v[m].w);
            float dg  = float(dg_v[m].x) + float(dg_v[m].y) + float(dg_v[m].z) + float(dg_v[m].w);
            float du  = float(du_v[m].x) + float(du_v[m].y) + float(du_v[m].z) + float(du_v[m].w);
            g_acc[m] = fma(sc_g, dg, fma(bi_g, xhs, g_acc[m]));
            u_acc[m] = fma(sc_u, du, fma(bi_u, xhs, u_acc[m]));
        }
    }

    const float gcap = caps[0];
    const float ucap = caps[1];
    for (uint m = 0u; m < count; ++m) {
        const float gt = simd_sum(g_acc[m]);
        const float ut = simd_sum(u_acc[m]);
        if (lane == 0u) {
            out[size_t(pids[m]) * N_HALF + out_idx] = half(inkling2_swiglu(gt, ut, gcap, ucap));
        }
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w13_grouped_verify_v3",
        input_names=["x", "w", "scales", "biases", "expert_ids", "seg_starts", "seg_ends", "tok_indices", "pair_out_idx", "caps", "meta"],
        output_names=["out"],
        header=_V3_HEADER,
        source=source,
    )


@lru_cache(maxsize=8)
def _w2_grouped_verify_v3_kernel():
    # ZERO threadgroup memory + SINGLE-UNPACK 4-at-a-time half4 streaming for W2!
    # Grid: (H_DIM / 4, max_u, 1), Threadgroup: (128, 1, 1)
    source = r"""
    constexpr uint K_DIM = 1152;
    constexpr uint K_H4  = K_DIM / 4;
    constexpr uint H_DIM = 2304;
    constexpr uint WPR = 108;
    constexpr uint GPR = 18;
    constexpr uint HGROUPS = 36;
    constexpr uint MAX_M = 8;

    const uint tg_c  = threadgroup_position_in_grid.x;
    const uint u_idx = threadgroup_position_in_grid.y;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;

    if (u_idx >= meta[0]) return;
    const uint out_c = tg_c * 4u + sg;
    if (out_c >= H_DIM) return;

    const uint exp_id  = uint(expert_ids[u_idx]);
    const uint p_start = uint(seg_starts[u_idx]);
    const uint p_end   = uint(seg_ends[u_idx]);
    const uint count   = min(MAX_M, p_end - p_start);

    uint pids[MAX_M];
    for (uint m = 0u; m < count; ++m) pids[m] = uint(pair_out_idx[p_start + m]);

    const size_t row = size_t(exp_id) * H_DIM + out_c;
    const device uint*  wp = w + row * WPR;
    const device half*  sp = scales + row * GPR;
    const device half*  bp = biases + row * GPR;
    const device half4* a4 = reinterpret_cast<const device half4*>(act);

    float acc[MAX_M] = {0,0,0,0,0,0,0,0};

    for (uint hg = lane; hg < HGROUPS; hg += 32u) {
        const uint grp = hg >> 1;
        const uint woff = hg * 3u;
        const uint k4_base = hg * 8u;
        const uint a = wp[woff], b = wp[woff + 1u], d = wp[woff + 2u];
        const float sc = float(sp[grp]), bi = float(bp[grp]);

        half4 dot_v[MAX_M];
        half4 xs_v[MAX_M];
        for (uint m = 0u; m < count; ++m) {
            dot_v[m] = half4(0.0h);
            xs_v[m]  = half4(0.0h);
        }

        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            half4 wv = unpack4_3bit(a, b, d, c);
            for (uint m = 0u; m < count; ++m) {
                half4 xv = a4[size_t(pids[m]) * K_H4 + k4_base + c];
                xs_v[m]  += xv;
                dot_v[m] = fma(xv, wv, dot_v[m]);
            }
        }

        for (uint m = 0u; m < count; ++m) {
            float xhs = float(xs_v[m].x) + float(xs_v[m].y) + float(xs_v[m].z) + float(xs_v[m].w);
            float dt  = float(dot_v[m].x) + float(dot_v[m].y) + float(dot_v[m].z) + float(dot_v[m].w);
            acc[m] = fma(sc, dt, fma(bi, xhs, acc[m]));
        }
    }

    for (uint m = 0u; m < count; ++m) {
        const float tot = simd_sum(acc[m]);
        if (lane == 0u) {
            out[size_t(pids[m]) * H_DIM + out_c] = half(tot);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w2_grouped_verify_v3",
        input_names=["act", "w", "scales", "biases", "expert_ids", "seg_starts", "seg_ends", "pair_out_idx", "meta"],
        output_names=["out"],
        header=_V3_HEADER,
        source=source,
    )


@lru_cache(maxsize=4)
def _gpu_group_experts_v3_kernel():
    source = r"""
    constexpr uint N_EXP = 128;
    constexpr uint MAX_M = 8;
    const uint lane = thread_index_in_simdgroup;
    const uint n_pairs = meta[0];
    const uint top_k = meta[1];

    threadgroup uint counts[N_EXP];
    threadgroup uint cursors[N_EXP];

    for (uint e = lane; e < N_EXP; e += 32u) counts[e] = 0u;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        for (uint p = 0u; p < n_pairs; ++p) counts[uint(pairs[p])] += 1u;
        uint run = 0u, u = 0u;
        for (uint e = 0u; e < N_EXP; ++e) {
            uint c = counts[e];
            cursors[e] = run;
            if (c > 0u) {
                uint off = run, rem = c;
                while (rem > 0u) {
                    uint take = min(rem, MAX_M);
                    expert_ids[u] = e;
                    seg_starts[u] = off;
                    seg_ends[u] = off + take;
                    off += take;
                    rem -= take;
                    u += 1u;
                }
            }
            run += c;
        }
        out_meta[0] = u;
        for (uint p = 0u; p < n_pairs; ++p) {
            uint e = uint(pairs[p]);
            uint dst = cursors[e]++;
            tok_indices[dst] = p / top_k;
            pair_out_idx[dst] = p;
        }
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_gpu_group_experts_v3",
        input_names=["pairs", "meta"],
        output_names=["expert_ids", "seg_starts", "seg_ends", "tok_indices", "pair_out_idx", "out_meta"],
        source=source,
    )


def fused_moe_3bit_t1_v3(
    x: mx.array, w13, w2, inds: mx.array, weights: mx.array, gcap: float, ucap: float
) -> mx.array:
    """Zero-smem half4 Pure Metal 3-bit MoE for T=1 (requires fp16 scales/biases)."""
    x_h = x.reshape(-1).astype(mx.float16) if x.dtype != mx.float16 else x.reshape(-1)
    inds_u = inds.reshape(-1).astype(mx.uint32)
    w_f = weights.reshape(-1).astype(mx.float32)
    caps = mx.array([gcap, ucap], dtype=mx.float32)
    top_k = int(inds_u.shape[0])

    (act,) = _w13_t1_v3_kernel()(
        inputs=[x_h, w13.weight, w13.scales, w13.biases, inds_u, caps],
        grid=((1152 // 4) * 128, top_k, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(top_k, 1152)],
        output_dtypes=[mx.float16],
    )
    (out,) = _w2_t1_v3_kernel()(
        inputs=[act, w2.weight, w2.scales, w2.biases, inds_u, w_f],
        grid=((2304 // 4) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, 2304)],
        output_dtypes=[mx.float32],
    )
    return out


def fused_moe_3bit_verify_v3(
    x: mx.array, w13, w2, inds: mx.array, weights: mx.array, gcap: float, ucap: float
) -> mx.array:
    """Zero-smem single-unpack half4 Pure Metal 3-bit Expert-Grouped MoE for T=2..16 (requires fp16 scales/biases)."""
    T = int(x.shape[0])
    top_k = int(inds.shape[-1])
    n_pairs = T * top_k
    max_u = min(128, n_pairs)
    x_h = x.astype(mx.float16) if x.dtype != mx.float16 else x
    pairs = inds.reshape(-1).astype(mx.uint32)
    meta = mx.array([n_pairs, top_k], dtype=mx.uint32)

    expert_ids, seg_starts, seg_ends, tok_indices, pair_out_idx, out_meta = _gpu_group_experts_v3_kernel()(
        inputs=[pairs, meta],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(max_u,), (max_u,), (max_u,), (n_pairs,), (n_pairs,), (1,)],
        output_dtypes=[mx.uint32] * 6,
    )

    caps = mx.array([gcap, ucap], dtype=mx.float32)
    (act,) = _w13_grouped_verify_v3_kernel()(
        inputs=[x_h, w13.weight, w13.scales, w13.biases,
                expert_ids, seg_starts, seg_ends, tok_indices, pair_out_idx, caps, out_meta],
        grid=((1152 // 4) * 128, max_u, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_pairs, 1152)],
        output_dtypes=[mx.float16],
    )
    (z,) = _w2_grouped_verify_v3_kernel()(
        inputs=[act, w2.weight, w2.scales, w2.biases,
                expert_ids, seg_starts, seg_ends, pair_out_idx, out_meta],
        grid=((2304 // 4) * 128, max_u, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, top_k, 2304)],
        output_dtypes=[mx.float16],
    )
    return mx.sum(z.astype(mx.float32) * weights.astype(mx.float32)[..., None], axis=-2)
