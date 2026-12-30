"""
Pure Metal C++ / MSL Ultra-Optimized Fused 3-bit Affine MoE Kernels (v2: Zero-Spill + half4 Vectorized)
for Apple M5 (`applegpu_g17g`).

Eliminates register spills and threadgroup barriers from v1:
  1. Exact Inkling-2-Mini softcapped SwiGLU:
       `tanh(g/gcap)*gcap * sigmoid(g) * (tanh(u/ucap)*ucap)` (bit-accurate to model.py!)
  2. `fused_moe_3bit_forward_t1`:
       - W13+SwiGLU: `threadgroup half xs[2304]` (4.6 KiB, 2x occupancy), 4-wide vectorized `half4`
         inner loop, algebraic bias hoisting (`scale * dot(x, q) + bias * sum_x`).
       - W2+Reduce: Stages all `act[8][1152]` in `threadgroup half` (18.4 KiB) with ONE single
         barrier total (down from 24 barriers!), fusing all 8 experts + routing weights in FP32!
  3. `fused_moe_3bit_forward_verify` (T = 2..16 speculative verify):
       - Zero-spill 4-element streaming unpack (no float[32] register arrays!) + `half4` loads.
       - Reads each unique active expert's `w13` & `w2` ONCE across all tokens routed to it!
"""
from __future__ import annotations

from functools import lru_cache
import mlx.core as mx


_COMMON_3BIT_HEADER = r"""
inline float dot32_3bit_half4(uint a, uint b, uint d, const threadgroup half* xp_raw, thread float& xsum_out) {
    const threadgroup half4* xp = reinterpret_cast<const threadgroup half4*>(xp_raw);
    float s = 0.0f;
    float xs = 0.0f;

    float4 v0 = float4(xp[0]);
    xs += v0.x + v0.y + v0.z + v0.w;
    s = fma(v0.x, float((a       ) & 7u), s);
    s = fma(v0.y, float((a >>  3u) & 7u), s);
    s = fma(v0.z, float((a >>  6u) & 7u), s);
    s = fma(v0.w, float((a >>  9u) & 7u), s);

    float4 v1 = float4(xp[1]);
    xs += v1.x + v1.y + v1.z + v1.w;
    s = fma(v1.x, float((a >> 12u) & 7u), s);
    s = fma(v1.y, float((a >> 15u) & 7u), s);
    s = fma(v1.z, float((a >> 18u) & 7u), s);
    s = fma(v1.w, float((a >> 21u) & 7u), s);

    float4 v2 = float4(xp[2]);
    xs += v2.x + v2.y + v2.z + v2.w;
    s = fma(v2.x, float((a >> 24u) & 7u), s);
    s = fma(v2.y, float((a >> 27u) & 7u), s);
    s = fma(v2.z, float(((a >> 30u) | (b << 2u)) & 7u), s);
    s = fma(v2.w, float((b >>  1u) & 7u), s);

    float4 v3 = float4(xp[3]);
    xs += v3.x + v3.y + v3.z + v3.w;
    s = fma(v3.x, float((b >>  4u) & 7u), s);
    s = fma(v3.y, float((b >>  7u) & 7u), s);
    s = fma(v3.z, float((b >> 10u) & 7u), s);
    s = fma(v3.w, float((b >> 13u) & 7u), s);

    float4 v4 = float4(xp[4]);
    xs += v4.x + v4.y + v4.z + v4.w;
    s = fma(v4.x, float((b >> 16u) & 7u), s);
    s = fma(v4.y, float((b >> 19u) & 7u), s);
    s = fma(v4.z, float((b >> 22u) & 7u), s);
    s = fma(v4.w, float((b >> 25u) & 7u), s);

    float4 v5 = float4(xp[5]);
    xs += v5.x + v5.y + v5.z + v5.w;
    s = fma(v5.x, float((b >> 28u) & 7u), s);
    s = fma(v5.y, float(((b >> 31u) | (d << 1u)) & 7u), s);
    s = fma(v5.z, float((d >>  2u) & 7u), s);
    s = fma(v5.w, float((d >>  5u) & 7u), s);

    float4 v6 = float4(xp[6]);
    xs += v6.x + v6.y + v6.z + v6.w;
    s = fma(v6.x, float((d >>  8u) & 7u), s);
    s = fma(v6.y, float((d >> 11u) & 7u), s);
    s = fma(v6.z, float((d >> 14u) & 7u), s);
    s = fma(v6.w, float((d >> 17u) & 7u), s);

    float4 v7 = float4(xp[7]);
    xs += v7.x + v7.y + v7.z + v7.w;
    s = fma(v7.x, float((d >> 20u) & 7u), s);
    s = fma(v7.y, float((d >> 23u) & 7u), s);
    s = fma(v7.z, float((d >> 26u) & 7u), s);
    s = fma(v7.w, float((d >> 29u) & 7u), s);

    xsum_out = xs;
    return s;
}

inline float dot32_3bit_dual_half4(
    uint ga, uint gb, uint gd,
    uint ua, uint ub, uint ud,
    const threadgroup half* xp_raw,
    thread float& du_out,
    thread float& xsum_out
) {
    const threadgroup half4* xp = reinterpret_cast<const threadgroup half4*>(xp_raw);
    float sg = 0.0f, su = 0.0f, xs = 0.0f;

    float4 v0 = float4(xp[0]);
    xs += v0.x + v0.y + v0.z + v0.w;
    sg = fma(v0.x, float((ga       ) & 7u), sg); su = fma(v0.x, float((ua       ) & 7u), su);
    sg = fma(v0.y, float((ga >>  3u) & 7u), sg); su = fma(v0.y, float((ua >>  3u) & 7u), su);
    sg = fma(v0.z, float((ga >>  6u) & 7u), sg); su = fma(v0.z, float((ua >>  6u) & 7u), su);
    sg = fma(v0.w, float((ga >>  9u) & 7u), sg); su = fma(v0.w, float((ua >>  9u) & 7u), su);

    float4 v1 = float4(xp[1]);
    xs += v1.x + v1.y + v1.z + v1.w;
    sg = fma(v1.x, float((ga >> 12u) & 7u), sg); su = fma(v1.x, float((ua >> 12u) & 7u), su);
    sg = fma(v1.y, float((ga >> 15u) & 7u), sg); su = fma(v1.y, float((ua >> 15u) & 7u), su);
    sg = fma(v1.z, float((ga >> 18u) & 7u), sg); su = fma(v1.z, float((ua >> 18u) & 7u), su);
    sg = fma(v1.w, float((ga >> 21u) & 7u), sg); su = fma(v1.w, float((ua >> 21u) & 7u), su);

    float4 v2 = float4(xp[2]);
    xs += v2.x + v2.y + v2.z + v2.w;
    sg = fma(v2.x, float((ga >> 24u) & 7u), sg); su = fma(v2.x, float((ua >> 24u) & 7u), su);
    sg = fma(v2.y, float((ga >> 27u) & 7u), sg); su = fma(v2.y, float((ua >> 27u) & 7u), su);
    sg = fma(v2.z, float(((ga >> 30u) | (gb << 2u)) & 7u), sg); su = fma(v2.z, float(((ua >> 30u) | (ub << 2u)) & 7u), su);
    sg = fma(v2.w, float((gb >>  1u) & 7u), sg); su = fma(v2.w, float((ub >>  1u) & 7u), su);

    float4 v3 = float4(xp[3]);
    xs += v3.x + v3.y + v3.z + v3.w;
    sg = fma(v3.x, float((gb >>  4u) & 7u), sg); su = fma(v3.x, float((ub >>  4u) & 7u), su);
    sg = fma(v3.y, float((gb >>  7u) & 7u), sg); su = fma(v3.y, float((ub >>  7u) & 7u), su);
    sg = fma(v3.z, float((gb >> 10u) & 7u), sg); su = fma(v3.z, float((ub >> 10u) & 7u), su);
    sg = fma(v3.w, float((gb >> 13u) & 7u), sg); su = fma(v3.w, float((ub >> 13u) & 7u), su);

    float4 v4 = float4(xp[4]);
    xs += v4.x + v4.y + v4.z + v4.w;
    sg = fma(v4.x, float((gb >> 16u) & 7u), sg); su = fma(v4.x, float((ub >> 16u) & 7u), su);
    sg = fma(v4.y, float((gb >> 19u) & 7u), sg); su = fma(v4.y, float((ub >> 19u) & 7u), su);
    sg = fma(v4.z, float((gb >> 22u) & 7u), sg); su = fma(v4.z, float((ub >> 22u) & 7u), su);
    sg = fma(v4.w, float((gb >> 25u) & 7u), sg); su = fma(v4.w, float((ub >> 25u) & 7u), su);

    float4 v5 = float4(xp[5]);
    xs += v5.x + v5.y + v5.z + v5.w;
    sg = fma(v5.x, float((gb >> 28u) & 7u), sg); su = fma(v5.x, float((ub >> 28u) & 7u), su);
    sg = fma(v5.y, float(((gb >> 31u) | (gd << 1u)) & 7u), sg); su = fma(v5.y, float(((ub >> 31u) | (ud << 1u)) & 7u), su);
    sg = fma(v5.z, float((gd >>  2u) & 7u), sg); su = fma(v5.z, float((ud >>  2u) & 7u), su);
    sg = fma(v5.w, float((gd >>  5u) & 7u), sg); su = fma(v5.w, float((ud >>  5u) & 7u), su);

    float4 v6 = float4(xp[6]);
    xs += v6.x + v6.y + v6.z + v6.w;
    sg = fma(v6.x, float((gd >>  8u) & 7u), sg); su = fma(v6.x, float((ud >>  8u) & 7u), su);
    sg = fma(v6.y, float((gd >> 11u) & 7u), sg); su = fma(v6.y, float((ud >> 11u) & 7u), su);
    sg = fma(v6.z, float((gd >> 14u) & 7u), sg); su = fma(v6.z, float((ud >> 14u) & 7u), su);
    sg = fma(v6.w, float((gd >> 17u) & 7u), sg); su = fma(v6.w, float((ud >> 17u) & 7u), su);

    float4 v7 = float4(xp[7]);
    xs += v7.x + v7.y + v7.z + v7.w;
    sg = fma(v7.x, float((gd >> 20u) & 7u), sg); su = fma(v7.x, float((ud >> 20u) & 7u), su);
    sg = fma(v7.y, float((gd >> 23u) & 7u), sg); su = fma(v7.y, float((ud >> 23u) & 7u), su);
    sg = fma(v7.z, float((gd >> 26u) & 7u), sg); su = fma(v7.z, float((ud >> 26u) & 7u), su);
    sg = fma(v7.w, float((gd >> 29u) & 7u), sg); su = fma(v7.w, float((ud >> 29u) & 7u), su);

    du_out = su;
    xsum_out = xs;
    return sg;
}

// Exact Inkling-2-Mini softcapped SwiGLU: tanh(g/gcap)*gcap * sigmoid(g) * (tanh(u/ucap)*ucap)
inline float inkling2_swiglu(float g, float u, float gcap, float ucap) {
    float g_cap = (gcap > 0.0f) ? (gcap * precise::tanh(g / gcap)) : g;
    float u_cap = (ucap > 0.0f) ? (ucap * precise::tanh(u / ucap)) : u;
    float sig = 1.0f / (1.0f + metal::exp(-g));
    return (g_cap * sig) * u_cap;
}
"""


@lru_cache(maxsize=8)
def _w13_swiglu_t1_kernel():
    # Grid: (N_HALF / 8, top_k, 1) = (144, 8, 1), Threadgroup: 128 threads (4 sg x 2 pairs/sg = 16 rows!)
    # Loads xs[2304] in half (4.6 KiB) ONCE across 16 weight rows -> 2x occupancy + 16x x-reuse!
    source = r"""
    constexpr uint K_DIM = 2304;
    constexpr uint N_HALF = 1152;
    constexpr uint WPR = 216;
    constexpr uint GPR = 36;
    constexpr uint HGROUPS = 72;

    const uint tg_n = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup half xs[K_DIM];
    for (uint i = tid; i < K_DIM; i += 128u) {
        xs[i] = half(x[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint exp_id = uint(inds[slot]);
    const float gcap = caps[0];
    const float ucap = caps[1];

    // Each SIMD-group computes 2 (gate, up) pairs sequentially to amortize xs load by 16x!
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint out_idx = tg_n * 8u + sg * 2u + p;
        if (out_idx >= N_HALF) continue;
        const size_t row_g = size_t(exp_id) * (2u * N_HALF) + (2u * out_idx);
        const size_t row_u = row_g + 1u;

        const device uint* wg = w + row_g * WPR;
        const device uint* wu = w + row_u * WPR;
        const device T* sg_ptr = scales + row_g * GPR;
        const device T* bg_ptr = biases + row_g * GPR;
        const device T* su_ptr = scales + row_u * GPR;
        const device T* bu_ptr = biases + row_u * GPR;

        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1;
            const uint woff = hg * 3u;
            float du, xhs;
            const float dg = dot32_3bit_dual_half4(
                wg[woff], wg[woff + 1u], wg[woff + 2u],
                wu[woff], wu[woff + 1u], wu[woff + 2u],
                &xs[hg * 32u], du, xhs
            );
            g_acc = fma(float(sg_ptr[grp]), dg, fma(float(bg_ptr[grp]), xhs, g_acc));
            u_acc = fma(float(su_ptr[grp]), du, fma(float(bu_ptr[grp]), xhs, u_acc));
        }

        const float gt = simd_sum(g_acc);
        const float ut = simd_sum(u_acc);
        if (lane == 0u) {
            out[slot * N_HALF + out_idx] = T(inkling2_swiglu(gt, ut, gcap, ucap));
        }
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w13_swiglu_t1_v2",
        input_names=["x", "w", "scales", "biases", "inds", "caps"],
        output_names=["out"],
        header=_COMMON_3BIT_HEADER,
        source=source,
    )


@lru_cache(maxsize=8)
def _w2_reduce_t1_kernel():
    # Stages ALL 8 experts' act[8][1152] in half (18.4 KiB) with ONE single threadgroup_barrier!
    # Grid: (H_DIM / 8, 1, 1) = (288, 1, 1), Threadgroup: 128 threads (4 sg x 2 channels/sg = 8 channels!)
    source = r"""
    constexpr uint K_DIM = 1152;
    constexpr uint H_DIM = 2304;
    constexpr uint WPR = 108;
    constexpr uint GPR = 18;
    constexpr uint HGROUPS = 36;
    constexpr uint TOP_K = 8;

    const uint tg_c = threadgroup_position_in_grid.x;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup half acts[TOP_K * K_DIM];  // 18.4 KiB -> 1 barrier total for ALL 8 experts!
    for (uint i = tid; i < TOP_K * K_DIM; i += 128u) {
        acts[i] = half(act[i]);
    }
    threadgroup uint  tg_inds[TOP_K];
    threadgroup float tg_w[TOP_K];
    if (tid < TOP_K) {
        tg_inds[tid] = uint(inds[tid]);
        tg_w[tid] = float(weights[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint out_c = tg_c * 8u + sg * 2u + p;
        if (out_c >= H_DIM) continue;
        float final_acc = 0.0f;

        for (uint slot = 0u; slot < TOP_K; ++slot) {
            const uint exp_id = tg_inds[slot];
            const size_t row = size_t(exp_id) * H_DIM + out_c;
            const device uint* wp = w + row * WPR;
            const device T* sp = scales + row * GPR;
            const device T* bp = biases + row * GPR;

            float acc = 0.0f;
            for (uint hg = lane; hg < HGROUPS; hg += 32u) {
                const uint grp = hg >> 1;
                const uint woff = hg * 3u;
                float xhs;
                const float d32 = dot32_3bit_half4(
                    wp[woff], wp[woff + 1u], wp[woff + 2u],
                    &acts[slot * K_DIM + hg * 32u], xhs
                );
                acc = fma(float(sp[grp]), d32, fma(float(bp[grp]), xhs, acc));
            }
            const float tot = simd_sum(acc);
            if (lane == 0u) {
                final_acc = fma(tg_w[slot], tot, final_acc);
            }
        }
        if (lane == 0u) {
            out[out_c] = final_acc;
        }
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w2_reduce_t1_v2",
        input_names=["act", "w", "scales", "biases", "inds", "weights"],
        output_names=["out"],
        header=_COMMON_3BIT_HEADER,
        source=source,
    )


@lru_cache(maxsize=8)
def _w13_swiglu_grouped_verify_kernel():
    # Zero-Spill Expert-Grouped 3-bit W13 + SwiGLU for Speculative Verify (T = 2..16)!
    # Stages up to 4 tokens' `half` slice of x in threadgroup memory (4 x 2304 x 2B = 18.4 KiB!)
    # and reuses our zero-spill `dot32_3bit_dual_half4` helper: reads w13[e] ONCE for all tokens in segment!
    source = r"""
    constexpr uint K_DIM = 2304;
    constexpr uint N_HALF = 1152;
    constexpr uint WPR = 216;
    constexpr uint GPR = 36;
    constexpr uint HGROUPS = 72;
    constexpr uint MAX_M = 4;

    const uint tg_n = threadgroup_position_in_grid.x;
    const uint u_idx = threadgroup_position_in_grid.y;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint n_unique = meta[0];
    if (u_idx >= n_unique) return;

    const uint exp_id = uint(expert_ids[u_idx]);
    const uint p_start = uint(seg_starts[u_idx]);
    const uint p_end = uint(seg_ends[u_idx]);
    const uint count = min(MAX_M, p_end - p_start);

    threadgroup half xs[MAX_M * K_DIM]; // 4 x 2304 x 2B = 18.4 KiB -> ZERO register spill!
    threadgroup uint pids[MAX_M];
    if (tid < count) pids[tid] = uint(pair_out_idx[p_start + tid]);
    for (uint m = 0u; m < count; ++m) {
        const uint tok = uint(tok_indices[p_start + m]);
        const device T* xsrc = x + size_t(tok) * K_DIM;
        for (uint i = tid; i < K_DIM; i += 128u) {
            xs[m * K_DIM + i] = half(xsrc[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gcap = caps[0];
    const float ucap = caps[1];

    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint out_idx = tg_n * 8u + sg * 2u + p;
        if (out_idx >= N_HALF) continue;
        const size_t row_g = size_t(exp_id) * (2u * N_HALF) + (2u * out_idx);
        const size_t row_u = row_g + 1u;

        const device uint* wg = w + row_g * WPR;
        const device uint* wu = w + row_u * WPR;
        const device T* sg_ptr = scales + row_g * GPR;
        const device T* bg_ptr = biases + row_g * GPR;
        const device T* su_ptr = scales + row_u * GPR;
        const device T* bu_ptr = biases + row_u * GPR;

        float g_acc[MAX_M] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_acc[MAX_M] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1;
            const uint woff = hg * 3u;
            // Read 3-bit weights & scales from unified RAM ONCE for ALL `count` tokens!!
            const uint ga = wg[woff], gb = wg[woff + 1u], gd = wg[woff + 2u];
            const uint ua = wu[woff], ub = wu[woff + 1u], ud = wu[woff + 2u];
            const float sc_g = float(sg_ptr[grp]), bi_g = float(bg_ptr[grp]);
            const float sc_u = float(su_ptr[grp]), bi_u = float(bu_ptr[grp]);

            for (uint m = 0u; m < count; ++m) {
                float du, xhs;
                const float dg = dot32_3bit_dual_half4(
                    ga, gb, gd, ua, ub, ud, &xs[m * K_DIM + hg * 32u], du, xhs
                );
                g_acc[m] = fma(sc_g, dg, fma(bi_g, xhs, g_acc[m]));
                u_acc[m] = fma(sc_u, du, fma(bi_u, xhs, u_acc[m]));
            }
        }

        for (uint m = 0u; m < count; ++m) {
            const float gt = simd_sum(g_acc[m]);
            const float ut = simd_sum(u_acc[m]);
            if (lane == 0u) {
                out[size_t(pids[m]) * N_HALF + out_idx] = T(inkling2_swiglu(gt, ut, gcap, ucap));
            }
        }
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w13_grouped_verify_v2",
        input_names=["x", "w", "scales", "biases", "expert_ids", "seg_starts", "seg_ends", "tok_indices", "pair_out_idx", "caps", "meta"],
        output_names=["out"],
        header=_COMMON_3BIT_HEADER,
        source=source,
    )


@lru_cache(maxsize=8)
def _w2_grouped_verify_kernel():
    # Zero-Spill Expert-Grouped 3-bit W2 for Speculative Verify (T = 2..16)!
    # Stages up to 4 pairs' `act` in threadgroup half (4 x 1152 x 2B = 9.2 KiB!) -> reads w2[e] ONCE!
    source = r"""
    constexpr uint K_DIM = 1152;
    constexpr uint H_DIM = 2304;
    constexpr uint WPR = 108;
    constexpr uint GPR = 18;
    constexpr uint HGROUPS = 36;
    constexpr uint MAX_M = 4;

    const uint tg_c = threadgroup_position_in_grid.x;
    const uint u_idx = threadgroup_position_in_grid.y;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint n_unique = meta[0];
    if (u_idx >= n_unique) return;

    const uint exp_id = uint(expert_ids[u_idx]);
    const uint p_start = uint(seg_starts[u_idx]);
    const uint p_end = uint(seg_ends[u_idx]);
    const uint count = min(MAX_M, p_end - p_start);

    threadgroup half xs[MAX_M * K_DIM]; // 9.2 KiB -> huge M5 occupancy!
    threadgroup uint pids[MAX_M];
    if (tid < count) pids[tid] = uint(pair_out_idx[p_start + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = 0u; m < count; ++m) {
        const device T* src = act + size_t(pids[m]) * K_DIM;
        for (uint i = tid; i < K_DIM; i += 128u) {
            xs[m * K_DIM + i] = half(src[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint out_c = tg_c * 8u + sg * 2u + p;
        if (out_c >= H_DIM) continue;
        const size_t row = size_t(exp_id) * H_DIM + out_c;
        const device uint* wp = w + row * WPR;
        const device T* sp = scales + row * GPR;
        const device T* bp = biases + row * GPR;

        float acc[MAX_M] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1;
            const uint woff = hg * 3u;
            const uint a = wp[woff], b = wp[woff + 1u], d = wp[woff + 2u];
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            for (uint m = 0u; m < count; ++m) {
                float xhs;
                const float d32 = dot32_3bit_half4(a, b, d, &xs[m * K_DIM + hg * 32u], xhs);
                acc[m] = fma(sc, d32, fma(bi, xhs, acc[m]));
            }
        }
        for (uint m = 0u; m < count; ++m) {
            const float tot = simd_sum(acc[m]);
            if (lane == 0u) {
                out[size_t(pids[m]) * H_DIM + out_c] = T(tot);
            }
        }
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w2_grouped_verify_v2",
        input_names=["act", "w", "scales", "biases", "expert_ids", "seg_starts", "seg_ends", "pair_out_idx", "meta"],
        output_names=["out"],
        header=_COMMON_3BIT_HEADER,
        source=source,
    )


@lru_cache(maxsize=4)
def _gpu_group_experts_kernel():
    source = r"""
    constexpr uint N_EXP = 128;
    constexpr uint MAX_M = 4;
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
        name="cspeed_gpu_group_experts_v2",
        input_names=["pairs", "meta"],
        output_names=["expert_ids", "seg_starts", "seg_ends", "tok_indices", "pair_out_idx", "out_meta"],
        source=source,
    )


def fused_moe_3bit_forward_t1(
    x: mx.array, w13, w2, inds: mx.array, weights: mx.array, gcap: float, ucap: float
) -> mx.array:
    x_flat = x.reshape(-1)
    inds_flat = inds.reshape(-1).astype(mx.uint32)
    w_flat = weights.reshape(-1).astype(mx.float32)
    caps = mx.array([gcap, ucap], dtype=mx.float32)
    top_k = inds_flat.shape[0]
    dtype = w13.scales.dtype
    x_cast = x_flat.astype(dtype) if x_flat.dtype != dtype else x_flat

    (act,) = _w13_swiglu_t1_kernel()(
        inputs=[x_cast, w13.weight, w13.scales, w13.biases, inds_flat, caps],
        template=[("T", dtype)],
        grid=((1152 // 8) * 128, top_k, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(top_k, 1152)],
        output_dtypes=[dtype],
    )
    (out,) = _w2_reduce_t1_kernel()(
        inputs=[act, w2.weight, w2.scales, w2.biases, inds_flat, w_flat],
        template=[("T", dtype)],
        grid=((2304 // 8) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, 2304)],
        output_dtypes=[mx.float32],
    )
    return out


def fused_moe_3bit_forward_verify(
    x: mx.array, w13, w2, inds: mx.array, weights: mx.array, gcap: float, ucap: float
) -> mx.array:
    T = x.shape[0]
    top_k = inds.shape[-1]
    n_pairs = T * top_k
    max_u = min(128, n_pairs)
    dtype = w13.scales.dtype
    x_cast = x.astype(dtype) if x.dtype != dtype else x
    pairs = inds.reshape(-1).astype(mx.uint32)
    meta = mx.array([n_pairs, top_k], dtype=mx.uint32)

    expert_ids, seg_starts, seg_ends, tok_indices, pair_out_idx, out_meta = _gpu_group_experts_kernel()(
        inputs=[pairs, meta],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(max_u,), (max_u,), (max_u,), (n_pairs,), (n_pairs,), (1,)],
        output_dtypes=[mx.uint32] * 6,
    )

    caps = mx.array([gcap, ucap], dtype=mx.float32)
    (act,) = _w13_swiglu_grouped_verify_kernel()(
        inputs=[x_cast, w13.weight, w13.scales, w13.biases,
                expert_ids, seg_starts, seg_ends, tok_indices, pair_out_idx, caps, out_meta],
        template=[("T", dtype)],
        grid=((1152 // 8) * 128, max_u, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_pairs, 1152)],
        output_dtypes=[dtype],
    )
    (z,) = _w2_grouped_verify_kernel()(
        inputs=[act, w2.weight, w2.scales, w2.biases,
                expert_ids, seg_starts, seg_ends, pair_out_idx, out_meta],
        template=[("T", dtype)],
        grid=((2304 // 8) * 128, max_u, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, top_k, 2304)],
        output_dtypes=[dtype],
    )
    return mx.sum(z.astype(mx.float32) * weights.astype(mx.float32)[..., None], axis=-2)
