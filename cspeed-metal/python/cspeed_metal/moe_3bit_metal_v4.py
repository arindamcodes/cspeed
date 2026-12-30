"""
Pure Metal C++ / MSL v4 Zero-Stack-Spill Register-Specialized 3-bit Affine MoE Kernels
for Apple M5 (`applegpu_g17g`).

Key Apple Silicon Metal Compiler Optimization:
  - Indexing local thread arrays with a runtime variable (`acc[m]`) forces Apple's Metal compiler
    to spill the entire array into slow device-backed thread-local stack memory (causing a 10x cliff!).
  - v4 uses `0 bytes` of threadgroup memory AND explicit compile-time scalar/vector registers
    (`g0..g3, u0..u3`) specialized for `count == 1, 2, 3, 4` tokens per expert segment (`MAX_M=4`),
    unpacking each 3-bit weight ONCE into `half4` and multiplying all tokens in-register with
    ZERO stack spills and MAXIMUM SIMD-group occupancy on Apple M5!
"""
from __future__ import annotations

from functools import lru_cache
import mlx.core as mx


_V4_HEADER = r"""
inline float inkling2_swiglu(float g, float u, float gcap, float ucap) {
    float g_cap = (gcap > 0.0f) ? (gcap * precise::tanh(g / gcap)) : g;
    float u_cap = (ucap > 0.0f) ? (ucap * precise::tanh(u / ucap)) : u;
    float sig = 1.0f / (1.0f + metal::exp(-g));
    return (g_cap * sig) * u_cap;
}

inline float h4sum(half4 v) {
    return float(v.x) + float(v.y) + float(v.z) + float(v.w);
}

#define UNPACK_STEP_0(a,b,d) half4(half((a       )&7u), half((a>> 3u)&7u), half((a>> 6u)&7u), half((a>> 9u)&7u))
#define UNPACK_STEP_1(a,b,d) half4(half((a>>12u)&7u), half((a>>15u)&7u), half((a>>18u)&7u), half((a>>21u)&7u))
#define UNPACK_STEP_2(a,b,d) half4(half((a>>24u)&7u), half((a>>27u)&7u), half(((a>>30u)|(b<<2u))&7u), half((b>>1u)&7u))
#define UNPACK_STEP_3(a,b,d) half4(half((b>> 4u)&7u), half((b>> 7u)&7u), half((b>>10u)&7u), half((b>>13u)&7u))
#define UNPACK_STEP_4(a,b,d) half4(half((b>>16u)&7u), half((b>>19u)&7u), half((b>>22u)&7u), half((b>>25u)&7u))
#define UNPACK_STEP_5(a,b,d) half4(half((b>>28u)&7u), half(((b>>31u)|(d<<1u))&7u), half((d>>2u)&7u), half((d>>5u)&7u))
#define UNPACK_STEP_6(a,b,d) half4(half((d>> 8u)&7u), half((d>>11u)&7u), half((d>>14u)&7u), half((d>>17u)&7u))
#define UNPACK_STEP_7(a,b,d) half4(half((d>>20u)&7u), half((d>>23u)&7u), half((d>>26u)&7u), half((d>>29u)&7u))

// 1-token dual (gate + up) 32-element half4 dot — 0 stack spills!
inline void dot32_dual_1(
    uint ga, uint gb, uint gd, uint ua, uint ub, uint ud,
    const device half4* xp0,
    thread float& dg0, thread float& du0, thread float& xs0
) {
    half4 ag0 = half4(0.0h), au0 = half4(0.0h), sx0 = half4(0.0h);
    #define STEP1(idx) { \
        half4 wg = UNPACK_STEP_##idx(ga,gb,gd); \
        half4 wu = UNPACK_STEP_##idx(ua,ub,ud); \
        half4 v0 = xp0[idx]; sx0 += v0; ag0 = fma(v0, wg, ag0); au0 = fma(v0, wu, au0); \
    }
    STEP1(0); STEP1(1); STEP1(2); STEP1(3); STEP1(4); STEP1(5); STEP1(6); STEP1(7);
    #undef STEP1
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
}

// 2-token dual (gate + up) 32-element half4 dot — unpacks weights ONCE for 2 tokens, 0 spills!
inline void dot32_dual_2(
    uint ga, uint gb, uint gd, uint ua, uint ub, uint ud,
    const device half4* xp0, const device half4* xp1,
    thread float& dg0, thread float& du0, thread float& xs0,
    thread float& dg1, thread float& du1, thread float& xs1
) {
    half4 ag0 = half4(0.0h), au0 = half4(0.0h), sx0 = half4(0.0h);
    half4 ag1 = half4(0.0h), au1 = half4(0.0h), sx1 = half4(0.0h);
    #define STEP2(idx) { \
        half4 wg = UNPACK_STEP_##idx(ga,gb,gd); \
        half4 wu = UNPACK_STEP_##idx(ua,ub,ud); \
        half4 v0 = xp0[idx]; sx0 += v0; ag0 = fma(v0, wg, ag0); au0 = fma(v0, wu, au0); \
        half4 v1 = xp1[idx]; sx1 += v1; ag1 = fma(v1, wg, ag1); au1 = fma(v1, wu, au1); \
    }
    STEP2(0); STEP2(1); STEP2(2); STEP2(3); STEP2(4); STEP2(5); STEP2(6); STEP2(7);
    #undef STEP2
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
    dg1 = h4sum(ag1); du1 = h4sum(au1); xs1 = h4sum(sx1);
}

// 3-token dual (gate + up) 32-element half4 dot — unpacks weights ONCE for 3 tokens, 0 spills!
inline void dot32_dual_3(
    uint ga, uint gb, uint gd, uint ua, uint ub, uint ud,
    const device half4* xp0, const device half4* xp1, const device half4* xp2,
    thread float& dg0, thread float& du0, thread float& xs0,
    thread float& dg1, thread float& du1, thread float& xs1,
    thread float& dg2, thread float& du2, thread float& xs2
) {
    half4 ag0 = half4(0.0h), au0 = half4(0.0h), sx0 = half4(0.0h);
    half4 ag1 = half4(0.0h), au1 = half4(0.0h), sx1 = half4(0.0h);
    half4 ag2 = half4(0.0h), au2 = half4(0.0h), sx2 = half4(0.0h);
    #define STEP3(idx) { \
        half4 wg = UNPACK_STEP_##idx(ga,gb,gd); \
        half4 wu = UNPACK_STEP_##idx(ua,ub,ud); \
        half4 v0 = xp0[idx]; sx0 += v0; ag0 = fma(v0, wg, ag0); au0 = fma(v0, wu, au0); \
        half4 v1 = xp1[idx]; sx1 += v1; ag1 = fma(v1, wg, ag1); au1 = fma(v1, wu, au1); \
        half4 v2 = xp2[idx]; sx2 += v2; ag2 = fma(v2, wg, ag2); au2 = fma(v2, wu, au2); \
    }
    STEP3(0); STEP3(1); STEP3(2); STEP3(3); STEP3(4); STEP3(5); STEP3(6); STEP3(7);
    #undef STEP3
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
    dg1 = h4sum(ag1); du1 = h4sum(au1); xs1 = h4sum(sx1);
    dg2 = h4sum(ag2); du2 = h4sum(au2); xs2 = h4sum(sx2);
}

// 4-token dual (gate + up) 32-element half4 dot — unpacks weights ONCE for 4 tokens, 0 spills!
inline void dot32_dual_4(
    uint ga, uint gb, uint gd, uint ua, uint ub, uint ud,
    const device half4* xp0, const device half4* xp1, const device half4* xp2, const device half4* xp3,
    thread float& dg0, thread float& du0, thread float& xs0,
    thread float& dg1, thread float& du1, thread float& xs1,
    thread float& dg2, thread float& du2, thread float& xs2,
    thread float& dg3, thread float& du3, thread float& xs3
) {
    half4 ag0 = half4(0.0h), au0 = half4(0.0h), sx0 = half4(0.0h);
    half4 ag1 = half4(0.0h), au1 = half4(0.0h), sx1 = half4(0.0h);
    half4 ag2 = half4(0.0h), au2 = half4(0.0h), sx2 = half4(0.0h);
    half4 ag3 = half4(0.0h), au3 = half4(0.0h), sx3 = half4(0.0h);
    #define STEP4(idx) { \
        half4 wg = UNPACK_STEP_##idx(ga,gb,gd); \
        half4 wu = UNPACK_STEP_##idx(ua,ub,ud); \
        half4 v0 = xp0[idx]; sx0 += v0; ag0 = fma(v0, wg, ag0); au0 = fma(v0, wu, au0); \
        half4 v1 = xp1[idx]; sx1 += v1; ag1 = fma(v1, wg, ag1); au1 = fma(v1, wu, au1); \
        half4 v2 = xp2[idx]; sx2 += v2; ag2 = fma(v2, wg, ag2); au2 = fma(v2, wu, au2); \
        half4 v3 = xp3[idx]; sx3 += v3; ag3 = fma(v3, wg, ag3); au3 = fma(v3, wu, au3); \
    }
    STEP4(0); STEP4(1); STEP4(2); STEP4(3); STEP4(4); STEP4(5); STEP4(6); STEP4(7);
    #undef STEP4
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
    dg1 = h4sum(ag1); du1 = h4sum(au1); xs1 = h4sum(sx1);
    dg2 = h4sum(ag2); du2 = h4sum(au2); xs2 = h4sum(sx2);
    dg3 = h4sum(ag3); du3 = h4sum(au3); xs3 = h4sum(sx3);
}

// Single-row W2 dot helpers for count = 1, 2, 3, 4 (0 stack spills!)
inline void dot32_w2_1(uint a, uint b, uint d, const device half4* xp0, thread float& d0, thread float& xs0) {
    half4 a0 = half4(0.0h), s0 = half4(0.0h);
    #define WSTEP1(idx) { half4 w = UNPACK_STEP_##idx(a,b,d); half4 v0 = xp0[idx]; s0 += v0; a0 = fma(v0, w, a0); }
    WSTEP1(0); WSTEP1(1); WSTEP1(2); WSTEP1(3); WSTEP1(4); WSTEP1(5); WSTEP1(6); WSTEP1(7);
    #undef WSTEP1
    d0 = h4sum(a0); xs0 = h4sum(s0);
}

inline void dot32_w2_2(uint a, uint b, uint d, const device half4* xp0, const device half4* xp1,
                       thread float& d0, thread float& xs0, thread float& d1, thread float& xs1) {
    half4 a0 = half4(0.0h), s0 = half4(0.0h), a1 = half4(0.0h), s1 = half4(0.0h);
    #define WSTEP2(idx) { half4 w = UNPACK_STEP_##idx(a,b,d); \
        half4 v0 = xp0[idx]; s0 += v0; a0 = fma(v0, w, a0); \
        half4 v1 = xp1[idx]; s1 += v1; a1 = fma(v1, w, a1); }
    WSTEP2(0); WSTEP2(1); WSTEP2(2); WSTEP2(3); WSTEP2(4); WSTEP2(5); WSTEP2(6); WSTEP2(7);
    #undef WSTEP2
    d0 = h4sum(a0); xs0 = h4sum(s0); d1 = h4sum(a1); xs1 = h4sum(s1);
}

inline void dot32_w2_3(uint a, uint b, uint d, const device half4* xp0, const device half4* xp1, const device half4* xp2,
                       thread float& d0, thread float& xs0, thread float& d1, thread float& xs1, thread float& d2, thread float& xs2) {
    half4 a0 = half4(0.0h), s0 = half4(0.0h), a1 = half4(0.0h), s1 = half4(0.0h), a2 = half4(0.0h), s2 = half4(0.0h);
    #define WSTEP3(idx) { half4 w = UNPACK_STEP_##idx(a,b,d); \
        half4 v0 = xp0[idx]; s0 += v0; a0 = fma(v0, w, a0); \
        half4 v1 = xp1[idx]; s1 += v1; a1 = fma(v1, w, a1); \
        half4 v2 = xp2[idx]; s2 += v2; a2 = fma(v2, w, a2); }
    WSTEP3(0); WSTEP3(1); WSTEP3(2); WSTEP3(3); WSTEP3(4); WSTEP3(5); WSTEP3(6); WSTEP3(7);
    #undef WSTEP3
    d0 = h4sum(a0); xs0 = h4sum(s0); d1 = h4sum(a1); xs1 = h4sum(s1); d2 = h4sum(a2); xs2 = h4sum(s2);
}

inline void dot32_w2_4(uint a, uint b, uint d, const device half4* xp0, const device half4* xp1, const device half4* xp2, const device half4* xp3,
                       thread float& d0, thread float& xs0, thread float& d1, thread float& xs1,
                       thread float& d2, thread float& xs2, thread float& d3, thread float& xs3) {
    half4 a0 = half4(0.0h), s0 = half4(0.0h), a1 = half4(0.0h), s1 = half4(0.0h);
    half4 a2 = half4(0.0h), s2 = half4(0.0h), a3 = half4(0.0h), s3 = half4(0.0h);
    #define WSTEP4(idx) { half4 w = UNPACK_STEP_##idx(a,b,d); \
        half4 v0 = xp0[idx]; s0 += v0; a0 = fma(v0, w, a0); \
        half4 v1 = xp1[idx]; s1 += v1; a1 = fma(v1, w, a1); \
        half4 v2 = xp2[idx]; s2 += v2; a2 = fma(v2, w, a2); \
        half4 v3 = xp3[idx]; s3 += v3; a3 = fma(v3, w, a3); }
    WSTEP4(0); WSTEP4(1); WSTEP4(2); WSTEP4(3); WSTEP4(4); WSTEP4(5); WSTEP4(6); WSTEP4(7);
    #undef WSTEP4
    d0 = h4sum(a0); xs0 = h4sum(s0); d1 = h4sum(a1); xs1 = h4sum(s1);
    d2 = h4sum(a2); xs2 = h4sum(s2); d3 = h4sum(a3); xs3 = h4sum(s3);
}
"""


@lru_cache(maxsize=4)
def _w13_t1_v4_kernel():
    source = r"""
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
        float dg, du, xhs;
        dot32_dual_1(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u], x4 + hg * 8u, dg, du, xhs);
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
        name="cspeed_moe_3bit_w13_t1_v4",
        input_names=["x", "w", "scales", "biases", "inds", "caps"],
        output_names=["out"],
        header=_V4_HEADER,
        source=source,
    )


@lru_cache(maxsize=4)
def _w2_t1_v4_kernel():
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
            float d32, xhs;
            dot32_w2_1(wp[woff], wp[woff+1u], wp[woff+2u], a4 + hg * 8u, d32, xhs);
            acc = fma(float(sp[grp]), d32, fma(float(bp[grp]), xhs, acc));
        }
        const float tot = simd_sum(acc);
        if (lane == 0u) {
            final_acc = fma(float(weights[slot]), tot, final_acc);
        }
    }
    if (lane == 0u) out[out_c] = final_acc;
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w2_t1_v4",
        input_names=["act", "w", "scales", "biases", "inds", "weights"],
        output_names=["out"],
        header=_V4_HEADER,
        source=source,
    )


@lru_cache(maxsize=4)
def _w13_verify_v4_kernel():
    source = r"""
    constexpr uint K_H4 = 2304 / 4;
    constexpr uint N_HALF = 1152;
    constexpr uint WPR = 216;
    constexpr uint GPR = 36;
    constexpr uint HGROUPS = 72;

    const uint tg_n  = threadgroup_position_in_grid.x;
    const uint u_idx = threadgroup_position_in_grid.y;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;

    if (u_idx >= meta[0]) return;
    const uint out_idx = tg_n * 4u + sg;
    if (out_idx >= N_HALF) return;

    const uint exp_id  = uint(expert_ids[u_idx]);
    const uint p_start = uint(seg_starts[u_idx]);
    const uint count   = uint(seg_ends[u_idx]) - p_start;

    const size_t row_g = size_t(exp_id) * (2u * N_HALF) + (2u * out_idx);
    const size_t row_u = row_g + 1u;

    const device uint*  wg = w + row_g * WPR;
    const device uint*  wu = w + row_u * WPR;
    const device half*  sg_ptr = scales + row_g * GPR;
    const device half*  bg_ptr = biases + row_g * GPR;
    const device half*  su_ptr = scales + row_u * GPR;
    const device half*  bu_ptr = biases + row_u * GPR;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    const float gcap = caps[0];
    const float ucap = caps[1];

    if (count == 1u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const uint p0 = pair_out_idx[p_start];
        float g0 = 0.0f, u0 = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1, woff = hg * 3u;
            float dg0, du0, xs0;
            dot32_dual_1(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u], xp0 + hg*8u, dg0, du0, xs0);
            g0 = fma(float(sg_ptr[grp]), dg0, fma(float(bg_ptr[grp]), xs0, g0));
            u0 = fma(float(su_ptr[grp]), du0, fma(float(bu_ptr[grp]), xs0, u0));
        }
        float gt0 = simd_sum(g0), ut0 = simd_sum(u0);
        if (lane == 0u) out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, gcap, ucap));
    } else if (count == 2u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float scg = float(sg_ptr[grp]), big = float(bg_ptr[grp]);
            const float scu = float(su_ptr[grp]), biu = float(bu_ptr[grp]);
            float dg0, du0, xs0, dg1, du1, xs1;
            dot32_dual_2(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u],
                         xp0 + k4, xp1 + k4, dg0, du0, xs0, dg1, du1, xs1);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
        }
        float gt0 = simd_sum(g0), ut0 = simd_sum(u0), gt1 = simd_sum(g1), ut1 = simd_sum(u1);
        if (lane == 0u) {
            out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, gcap, ucap));
            out[size_t(p1) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, gcap, ucap));
        }
    } else if (count == 3u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const device half4* xp2 = x4 + size_t(tok_indices[p_start + 2u]) * K_H4;
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u], p2 = pair_out_idx[p_start + 2u];
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float scg = float(sg_ptr[grp]), big = float(bg_ptr[grp]);
            const float scu = float(su_ptr[grp]), biu = float(bu_ptr[grp]);
            float dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2;
            dot32_dual_3(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u],
                         xp0 + k4, xp1 + k4, xp2 + k4, dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
            g2 = fma(scg, dg2, fma(big, xs2, g2)); u2 = fma(scu, du2, fma(biu, xs2, u2));
        }
        float gt0 = simd_sum(g0), ut0 = simd_sum(u0), gt1 = simd_sum(g1), ut1 = simd_sum(u1), gt2 = simd_sum(g2), ut2 = simd_sum(u2);
        if (lane == 0u) {
            out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, gcap, ucap));
            out[size_t(p1) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, gcap, ucap));
            out[size_t(p2) * N_HALF + out_idx] = half(inkling2_swiglu(gt2, ut2, gcap, ucap));
        }
    } else {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const device half4* xp2 = x4 + size_t(tok_indices[p_start + 2u]) * K_H4;
        const device half4* xp3 = x4 + size_t(tok_indices[p_start + 3u]) * K_H4;
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        const uint p2 = pair_out_idx[p_start + 2u], p3 = pair_out_idx[p_start + 3u];
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float scg = float(sg_ptr[grp]), big = float(bg_ptr[grp]);
            const float scu = float(su_ptr[grp]), biu = float(bu_ptr[grp]);
            float dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2, dg3, du3, xs3;
            dot32_dual_4(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u],
                         xp0 + k4, xp1 + k4, xp2 + k4, xp3 + k4,
                         dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2, dg3, du3, xs3);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
            g2 = fma(scg, dg2, fma(big, xs2, g2)); u2 = fma(scu, du2, fma(biu, xs2, u2));
            g3 = fma(scg, dg3, fma(big, xs3, g3)); u3 = fma(scu, du3, fma(biu, xs3, u3));
        }
        float gt0 = simd_sum(g0), ut0 = simd_sum(u0), gt1 = simd_sum(g1), ut1 = simd_sum(u1);
        float gt2 = simd_sum(g2), ut2 = simd_sum(u2), gt3 = simd_sum(g3), ut3 = simd_sum(u3);
        if (lane == 0u) {
            out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, gcap, ucap));
            out[size_t(p1) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, gcap, ucap));
            out[size_t(p2) * N_HALF + out_idx] = half(inkling2_swiglu(gt2, ut2, gcap, ucap));
            out[size_t(p3) * N_HALF + out_idx] = half(inkling2_swiglu(gt3, ut3, gcap, ucap));
        }
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w13_verify_v4",
        input_names=["x", "w", "scales", "biases", "expert_ids", "seg_starts", "seg_ends", "tok_indices", "pair_out_idx", "caps", "meta"],
        output_names=["out"],
        header=_V4_HEADER,
        source=source,
    )


@lru_cache(maxsize=4)
def _w2_verify_v4_kernel():
    source = r"""
    constexpr uint K_H4 = 1152 / 4;
    constexpr uint H_DIM = 2304;
    constexpr uint WPR = 108;
    constexpr uint GPR = 18;
    constexpr uint HGROUPS = 36;

    const uint tg_c  = threadgroup_position_in_grid.x;
    const uint u_idx = threadgroup_position_in_grid.y;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;

    if (u_idx >= meta[0]) return;
    const uint out_c = tg_c * 4u + sg;
    if (out_c >= H_DIM) return;

    const uint exp_id  = uint(expert_ids[u_idx]);
    const uint p_start = uint(seg_starts[u_idx]);
    const uint count   = uint(seg_ends[u_idx]) - p_start;

    const size_t row = size_t(exp_id) * H_DIM + out_c;
    const device uint*  wp = w + row * WPR;
    const device half*  sp = scales + row * GPR;
    const device half*  bp = biases + row * GPR;
    const device half4* a4 = reinterpret_cast<const device half4*>(act);

    if (count == 1u) {
        const uint p0 = pair_out_idx[p_start];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        float a0 = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1, woff = hg * 3u;
            float d0, xs0;
            dot32_w2_1(wp[woff], wp[woff+1u], wp[woff+2u], xp0 + hg*8u, d0, xs0);
            a0 = fma(float(sp[grp]), d0, fma(float(bp[grp]), xs0, a0));
        }
        float t0 = simd_sum(a0);
        if (lane == 0u) out[size_t(p0) * H_DIM + out_c] = half(t0);
    } else if (count == 2u) {
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        const device half4* xp1 = a4 + size_t(p1) * K_H4;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0, xs0, d1, xs1;
            dot32_w2_2(wp[woff], wp[woff+1u], wp[woff+2u], xp0 + k4, xp1 + k4, d0, xs0, d1, xs1);
            a0 = fma(sc, d0, fma(bi, xs0, a0));
            a1 = fma(sc, d1, fma(bi, xs1, a1));
        }
        float t0 = simd_sum(a0), t1 = simd_sum(a1);
        if (lane == 0u) {
            out[size_t(p0) * H_DIM + out_c] = half(t0);
            out[size_t(p1) * H_DIM + out_c] = half(t1);
        }
    } else if (count == 3u) {
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u], p2 = pair_out_idx[p_start + 2u];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        const device half4* xp1 = a4 + size_t(p1) * K_H4;
        const device half4* xp2 = a4 + size_t(p2) * K_H4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0, xs0, d1, xs1, d2, xs2;
            dot32_w2_3(wp[woff], wp[woff+1u], wp[woff+2u], xp0 + k4, xp1 + k4, xp2 + k4, d0, xs0, d1, xs1, d2, xs2);
            a0 = fma(sc, d0, fma(bi, xs0, a0));
            a1 = fma(sc, d1, fma(bi, xs1, a1));
            a2 = fma(sc, d2, fma(bi, xs2, a2));
        }
        float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2);
        if (lane == 0u) {
            out[size_t(p0) * H_DIM + out_c] = half(t0);
            out[size_t(p1) * H_DIM + out_c] = half(t1);
            out[size_t(p2) * H_DIM + out_c] = half(t2);
        }
    } else {
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        const uint p2 = pair_out_idx[p_start + 2u], p3 = pair_out_idx[p_start + 3u];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        const device half4* xp1 = a4 + size_t(p1) * K_H4;
        const device half4* xp2 = a4 + size_t(p2) * K_H4;
        const device half4* xp3 = a4 + size_t(p3) * K_H4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint hg = lane; hg < HGROUPS; hg += 32u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0, xs0, d1, xs1, d2, xs2, d3, xs3;
            dot32_w2_4(wp[woff], wp[woff+1u], wp[woff+2u], xp0 + k4, xp1 + k4, xp2 + k4, xp3 + k4,
                       d0, xs0, d1, xs1, d2, xs2, d3, xs3);
            a0 = fma(sc, d0, fma(bi, xs0, a0));
            a1 = fma(sc, d1, fma(bi, xs1, a1));
            a2 = fma(sc, d2, fma(bi, xs2, a2));
            a3 = fma(sc, d3, fma(bi, xs3, a3));
        }
        float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
        if (lane == 0u) {
            out[size_t(p0) * H_DIM + out_c] = half(t0);
            out[size_t(p1) * H_DIM + out_c] = half(t1);
            out[size_t(p2) * H_DIM + out_c] = half(t2);
            out[size_t(p3) * H_DIM + out_c] = half(t3);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="cspeed_moe_3bit_w2_verify_v4",
        input_names=["act", "w", "scales", "biases", "expert_ids", "seg_starts", "seg_ends", "pair_out_idx", "meta"],
        output_names=["out"],
        header=_V4_HEADER,
        source=source,
    )


@lru_cache(maxsize=4)
def _gpu_group_experts_v4_kernel():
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
        name="cspeed_gpu_group_experts_v4",
        input_names=["pairs", "meta"],
        output_names=["expert_ids", "seg_starts", "seg_ends", "tok_indices", "pair_out_idx", "out_meta"],
        source=source,
    )


def fused_moe_3bit_t1_v4(x: mx.array, w13, w2, inds: mx.array, weights: mx.array, gcap: float, ucap: float) -> mx.array:
    x_h = x.reshape(-1).astype(mx.float16) if x.dtype != mx.float16 else x.reshape(-1)
    inds_u = inds.reshape(-1).astype(mx.uint32)
    w_f = weights.reshape(-1).astype(mx.float32)
    caps = mx.array([gcap, ucap], dtype=mx.float32)
    top_k = int(inds_u.shape[0])

    (act,) = _w13_t1_v4_kernel()(
        inputs=[x_h, w13.weight, w13.scales, w13.biases, inds_u, caps],
        grid=((1152 // 4) * 128, top_k, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(top_k, 1152)],
        output_dtypes=[mx.float16],
    )
    (out,) = _w2_t1_v4_kernel()(
        inputs=[act, w2.weight, w2.scales, w2.biases, inds_u, w_f],
        grid=((2304 // 4) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, 2304)],
        output_dtypes=[mx.float32],
    )
    return out


def fused_moe_3bit_verify_v4(x: mx.array, w13, w2, inds: mx.array, weights: mx.array, gcap: float, ucap: float) -> mx.array:
    T = int(x.shape[0])
    top_k = int(inds.shape[-1])
    n_pairs = T * top_k
    max_u = min(128, n_pairs)
    x_h = x.astype(mx.float16) if x.dtype != mx.float16 else x
    pairs = inds.reshape(-1).astype(mx.uint32)
    meta = mx.array([n_pairs, top_k], dtype=mx.uint32)

    expert_ids, seg_starts, seg_ends, tok_indices, pair_out_idx, out_meta = _gpu_group_experts_v4_kernel()(
        inputs=[pairs, meta],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(max_u,), (max_u,), (max_u,), (n_pairs,), (n_pairs,), (1,)],
        output_dtypes=[mx.uint32] * 6,
    )

    caps = mx.array([gcap, ucap], dtype=mx.float32)
    (act,) = _w13_verify_v4_kernel()(
        inputs=[x_h, w13.weight, w13.scales, w13.biases,
                expert_ids, seg_starts, seg_ends, tok_indices, pair_out_idx, caps, out_meta],
        grid=((1152 // 4) * 128, max_u, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_pairs, 1152)],
        output_dtypes=[mx.float16],
    )
    (z,) = _w2_verify_v4_kernel()(
        inputs=[act, w2.weight, w2.scales, w2.biases,
                expert_ids, seg_starts, seg_ends, pair_out_idx, out_meta],
        grid=((2304 // 4) * 128, max_u, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, top_k, 2304)],
        output_dtypes=[mx.float16],
    )
    return mx.sum(z.astype(mx.float32) * weights.astype(mx.float32)[..., None], axis=-2)
