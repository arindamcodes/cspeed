// ============================================================================
// cspeed-metal-native: Pure Metal 4 / MSL Standalone Inkling-2-Mini Shaders
// Target: Apple Silicon M5 (applegpu_g17g, Unified Memory, 0-spill half4)
// ============================================================================
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

// ----------------------------------------------------------------------------
// Shared helpers
// ----------------------------------------------------------------------------
inline float h4sum(half4 v) {
    return float(v.x) + float(v.y) + float(v.z) + float(v.w);
}

inline float sub8_sum(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v;
}

inline float sub16_sum(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 8);
    return v;
}

inline float sub4_sum(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    return v;
}

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + metal::exp(-x));
}

inline float inkling2_swiglu(float g, float u, float gcap, float ucap) {
    float g_cap = (gcap > 0.0f) ? (gcap * metal::precise::tanh(g / gcap)) : g;
    float u_cap = (ucap > 0.0f) ? (ucap * metal::precise::tanh(u / ucap)) : u;
    float sig = 1.0f / (1.0f + metal::exp(-g));
    return (g_cap * sig) * u_cap;
}

inline float bf16_round(float v) {
    return float(bfloat(v));
}

// ----------------------------------------------------------------------------
// 1. Token Embedding Lookup (4-bit or 8-bit affine, gs=64) + Embed RMSNorm
// Grid: (T, 1, 1) threadgroups of 256 threads
// ----------------------------------------------------------------------------
struct EmbedParams {
    uint T;
    uint H;
    uint bits;
    uint wpr;      // uint32 words per row
    uint gpr;      // groups per row (H / 64)
    float eps;
};

kernel void inkling2_embed_rmsnorm(
    const device int*    token_ids [[buffer(0)]],
    const device uint*   weight    [[buffer(1)]],
    const device half*   scales    [[buffer(2)]],
    const device half*   biases    [[buffer(3)]],
    const device float*  norm_w    [[buffer(4)]],
    device half*         out_h     [[buffer(5)]],
    constant EmbedParams& p        [[buffer(6)]],
    uint t     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    const uint tok = uint(token_ids[t]);
    const device uint* wrow = weight + size_t(tok) * p.wpr;
    const device half* srow = scales + size_t(tok) * p.gpr;
    const device half* brow = biases + size_t(tok) * p.gpr;

    threadgroup float buf[2304];
    threadgroup float sg_sum[8];

    float sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const uint grp = h >> 6;
        float qval;
        if (p.bits == 8u) {
            uint word = wrow[h >> 2];
            uint byte_idx = h & 3u;
            qval = float((word >> (byte_idx * 8u)) & 0xFFu);
        } else {
            // 4-bit affine
            uint word = wrow[h >> 3];
            uint nib_idx = h & 7u;
            qval = float((word >> (nib_idx * 4u)) & 0xFu);
        }
        float val = fma(float(srow[grp]), qval, float(brow[grp]));
        buf[h] = val;
        sq = fma(val, val, sq);
    }

    float s = simd_sum(sq);
    if (lane == 0u) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_sum[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0u) sg_sum[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];

    device half* dst = out_h + size_t(t) * p.H;
    for (uint h = tid; h < p.H; h += 256u) {
        dst[h] = half(buf[h] * inv * norm_w[h]);
    }
}

// ----------------------------------------------------------------------------
// 2. Unit-RMS helper + Layer 0 input norm (when num_blocks == 0)
// Grid: (T, 1, 1) threadgroups of 256 threads
// ----------------------------------------------------------------------------
struct Layer0PreParams {
    uint T;
    uint H;
    float eps;
};

kernel void inkling2_layer0_pre(
    const device half*  h_in    [[buffer(0)]],
    const device float* norm_w  [[buffer(1)]],
    device half*        xq_out  [[buffer(2)]],
    device float*       hn_out  [[buffer(3)]],
    constant Layer0PreParams& p [[buffer(4)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    const device half* src = h_in + size_t(t) * p.H;
    threadgroup float sg_sum[8];
    float sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        float v = float(src[h]);
        sq = fma(v, v, sq);
    }
    float s = simd_sum(sq);
    if (lane == 0u) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_sum[lane] : 0.0f);
        if (lane == 0u) sg_sum[0] = metal::precise::rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    device half*  xq = xq_out + size_t(t) * p.H;
    device float* hn = hn_out + size_t(t) * p.H;
    for (uint h = tid; h < p.H; h += 256u) {
        float v = float(src[h]) * inv;
        hn[h] = v;
        xq[h] = half(v * norm_w[h]);
    }
}

// ----------------------------------------------------------------------------
// 3. Fused AttnRes Mix + Optional Unit-RMS Partial + Optional Output RMSNorm
// Supports num_blocks in [1..4], num_queries in [1..4].
// blocks_buf layout: block b at offset b * blocks_stride_floats + t * H.
// Grid: (T, 1, 1) threadgroups of 256 threads
// ----------------------------------------------------------------------------
struct AttnResParams {
    uint T;
    uint H;
    uint num_blocks;     // 1..4 (completed blocks; partial is an extra source)
    uint num_queries;    // 1, 3, or 4
    uint blocks_stride;  // floats between block b and b+1 (= MAX_T * H)
    uint partial_is_f32; // 0 = half, 1 = float
    uint partial_already_unit; // 1 for bank (already unit-rms fp32)
    uint do_norm;        // 1 = apply norm_w & write out_half (+ out_f32 if want_f32), 0 = write mixed fp32 [T, Q, H]
    uint want_f32;       // 1 = also write normalized fp32 to out_f32
    uint want_partial;   // 1 = write unit-rms partial to hn_out
    float scale;         // 1 / sqrt(H)
    float eps;           // 1e-6
};

kernel void inkling2_attn_res_fused(
    const device float* blocks_buf [[buffer(0)]],
    const device void*  partial_in [[buffer(1)]],
    const device float* query      [[buffer(2)]],
    const device float* norm_w     [[buffer(3)]],
    device half*        out_half   [[buffer(4)]], // [Q, T, H] when do_norm=1
    device float*       out_f32    [[buffer(5)]], // [T, Q, H] when do_norm=0, or [Q, T, H] when do_norm=1 & want_f32=1
    device float*       hn_out     [[buffer(6)]], // [T, H] when want_partial=1
    constant AttnResParams& p      [[buffer(7)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    const uint H = p.H;
    const uint NB = p.num_blocks;
    const uint NS = NB + 1u;  // <= 5
    const uint Q  = p.num_queries; // <= 4

    threadgroup float ps[2304];
    threadgroup float sg_red[8];
    threadgroup float w_smem[20]; // max 5 * 4

    // Step A: load & unit-RMS partial into ps[]
    float sq = 0.0f;
    if (p.partial_is_f32) {
        const device float* src = reinterpret_cast<const device float*>(partial_in) + size_t(t) * H;
        for (uint h = tid; h < H; h += 256u) {
            float v = src[h];
            ps[h] = v;
            sq = fma(v, v, sq);
        }
    } else {
        const device half* src = reinterpret_cast<const device half*>(partial_in) + size_t(t) * H;
        for (uint h = tid; h < H; h += 256u) {
            float v = float(src[h]);
            ps[h] = v;
            sq = fma(v, v, sq);
        }
    }
    if (!p.partial_already_unit) {
        float s = simd_sum(sq);
        if (lane == 0u) sg_red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? sg_red[lane] : 0.0f);
            if (lane == 0u) sg_red[0] = metal::precise::rsqrt(tot / float(H) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_red[0];
        for (uint h = tid; h < H; h += 256u) {
            float pv = ps[h] * inv;
            ps[h] = pv;
            if (p.want_partial) hn_out[size_t(t) * H + h] = pv;
        }
    } else if (p.want_partial) {
        for (uint h = tid; h < H; h += 256u) {
            hn_out[size_t(t) * H + h] = ps[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step B: dot products of each source (0..NB-1 in blocks_buf, NB in ps) with each query (0..Q-1)
    // Reduce per (n, qi) pair without runtime-indexed thread arrays
    for (uint qi = 0u; qi < Q; ++qi) {
        const device float* qrow = query + size_t(qi) * H;
        for (uint n = 0u; n < NS; ++n) {
            float acc = 0.0f;
            if (n < NB) {
                const device float* brow = blocks_buf + size_t(n) * p.blocks_stride + size_t(t) * H;
                for (uint h = tid; h < H; h += 256u) {
                    acc = fma(brow[h], qrow[h], acc);
                }
            } else {
                for (uint h = tid; h < H; h += 256u) {
                    acc = fma(ps[h], qrow[h], acc);
                }
            }
            float s = simd_sum(acc);
            if (lane == 0u) sg_red[sg] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum(lane < 8u ? sg_red[lane] : 0.0f);
                if (lane == 0u) w_smem[qi * NS + n] = tot * p.scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Softmax across NS sources for query qi (done by thread 0)
        if (tid == 0u) {
            float mx = -INFINITY;
            for (uint n = 0u; n < NS; ++n) mx = max(mx, w_smem[qi * NS + n]);
            float z = 0.0f;
            for (uint n = 0u; n < NS; ++n) {
                float e = metal::exp(w_smem[qi * NS + n] - mx);
                w_smem[qi * NS + n] = e;
                z += e;
            }
            float iz = 1.0f / z;
            for (uint n = 0u; n < NS; ++n) w_smem[qi * NS + n] *= iz;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step C: weighted sum (+ optional RMSNorm)
    const device float* b0 = (NB > 0u) ? (blocks_buf + 0u * p.blocks_stride + size_t(t) * H) : nullptr;
    const device float* b1 = (NB > 1u) ? (blocks_buf + 1u * p.blocks_stride + size_t(t) * H) : nullptr;
    const device float* b2 = (NB > 2u) ? (blocks_buf + 2u * p.blocks_stride + size_t(t) * H) : nullptr;
    const device float* b3 = (NB > 3u) ? (blocks_buf + 3u * p.blocks_stride + size_t(t) * H) : nullptr;

    if (!p.do_norm) {
        for (uint qi = 0u; qi < Q; ++qi) {
            const float w0 = w_smem[qi * NS + 0u];
            const float w1 = (NS > 1u) ? w_smem[qi * NS + 1u] : 0.0f;
            const float w2 = (NS > 2u) ? w_smem[qi * NS + 2u] : 0.0f;
            const float w3 = (NS > 3u) ? w_smem[qi * NS + 3u] : 0.0f;
            const float w4 = (NS > 4u) ? w_smem[qi * NS + 4u] : 0.0f;
            device float* dst = out_f32 + (size_t(t) * Q + qi) * H;
            for (uint h = tid; h < H; h += 256u) {
                float v = 0.0f;
                if (NB == 1u)      v = fma(w0, b0[h], w1 * ps[h]);
                else if (NB == 2u) v = fma(w0, b0[h], fma(w1, b1[h], w2 * ps[h]));
                else if (NB == 3u) v = fma(w0, b0[h], fma(w1, b1[h], fma(w2, b2[h], w3 * ps[h])));
                else               v = fma(w0, b0[h], fma(w1, b1[h], fma(w2, b2[h], fma(w3, b3[h], w4 * ps[h]))));
                dst[h] = v;
            }
        }
    } else {
        // Compute mix -> RMSNorm -> write out_half [Q, T, H] (+ out_f32 [Q, T, H] if want_f32)
        threadgroup float mix_buf[2304];
        for (uint qi = 0u; qi < Q; ++qi) {
            const float w0 = w_smem[qi * NS + 0u];
            const float w1 = (NS > 1u) ? w_smem[qi * NS + 1u] : 0.0f;
            const float w2 = (NS > 2u) ? w_smem[qi * NS + 2u] : 0.0f;
            const float w3 = (NS > 3u) ? w_smem[qi * NS + 3u] : 0.0f;
            const float w4 = (NS > 4u) ? w_smem[qi * NS + 4u] : 0.0f;
            float msq = 0.0f;
            for (uint h = tid; h < H; h += 256u) {
                float v = 0.0f;
                if (NB == 1u)      v = fma(w0, b0[h], w1 * ps[h]);
                else if (NB == 2u) v = fma(w0, b0[h], fma(w1, b1[h], w2 * ps[h]));
                else if (NB == 3u) v = fma(w0, b0[h], fma(w1, b1[h], fma(w2, b2[h], w3 * ps[h])));
                else               v = fma(w0, b0[h], fma(w1, b1[h], fma(w2, b2[h], fma(w3, b3[h], w4 * ps[h]))));
                mix_buf[h] = v;
                msq = fma(v, v, msq);
            }
            float s = simd_sum(msq);
            if (lane == 0u) sg_red[sg] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum(lane < 8u ? sg_red[lane] : 0.0f);
                if (lane == 0u) sg_red[0] = metal::precise::rsqrt(tot / float(H) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv = sg_red[0];
            const device float* nw = norm_w + size_t(qi) * H;
            device half* dst_h = out_half + (size_t(qi) * p.T + t) * H;
            device float* dst_f = out_f32 + (size_t(qi) * p.T + t) * H;
            for (uint h = tid; h < H; h += 256u) {
                half o = half(mix_buf[h] * inv * nw[h]);
                dst_h[h] = o;
                if (p.want_f32) dst_f[h] = float(o);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Loop Controller: Fused Unit-RMS + Down Projection (BF16) -> low [N, T, R]
// Grid: (R, N, T) threadgroups of 128 threads
// ----------------------------------------------------------------------------
struct LoopDownParams {
    uint T;
    uint H;
    uint R;
    uint m0;         // 0 for attn (N=3), 3 for mlp (N=1)
    uint xq_multi;   // 1 if mixed has 3 queries (full layer), 0 if 1 query (sliding or mlp)
    uint xq_stride;  // queries per token in mixed (1 or 3)
};

kernel void inkling2_loop_down_bf16(
    const device float*  mixed    [[buffer(0)]], // [T, xq_stride, H]
    const device float*  messages [[buffer(1)]], // [T, 4, H]
    const device ushort* down_t   [[buffer(2)]], // [4, 2, R, H] bf16 as ushort
    device float*        low      [[buffer(3)]], // [N, T, R]
    constant LoopDownParams& p    [[buffer(4)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint tid = tid3.x;
    const uint r = tgp.x;
    const uint i = tgp.y;
    const uint t = tgp.z;
    const uint H = p.H;
    const uint VECS = H / 4u; // 576

    const device float4* xp = reinterpret_cast<const device float4*>(
        mixed + (size_t(t) * p.xq_stride + (p.xq_multi ? i : 0u)) * H);
    const device float4* mp = reinterpret_cast<const device float4*>(
        messages + (size_t(t) * 4u + p.m0 + i) * H);
    const device uint2* dxp = reinterpret_cast<const device uint2*>(
        down_t + (((size_t(p.m0 + i) * 2u + 0u) * p.R + r) * H));
    const device uint2* dmp = reinterpret_cast<const device uint2*>(
        down_t + (((size_t(p.m0 + i) * 2u + 1u) * p.R + r) * H));

    float ax = 0.0f, am = 0.0f;
    for (uint idx = tid; idx < VECS; idx += 128u) {
        float4 xw = xp[idx];
        float4 mw = mp[idx];
        ax = fma(xw.x, xw.x, fma(xw.y, xw.y, fma(xw.z, xw.z, fma(xw.w, xw.w, ax))));
        am = fma(mw.x, mw.x, fma(mw.y, mw.y, fma(mw.z, mw.z, fma(mw.w, mw.w, am))));
    }
    threadgroup float sgs[8];
    float sx = simd_sum(ax);
    float sm = simd_sum(am);
    if (lane == 0u) { sgs[sg] = sx; sgs[4u + sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_x = metal::precise::rsqrt((sgs[0] + sgs[1] + sgs[2] + sgs[3]) / float(H) + 1e-6f);
    const float inv_m = metal::precise::rsqrt((sgs[4] + sgs[5] + sgs[6] + sgs[7]) / float(H) + 1e-6f);

    float acc = 0.0f;
    for (uint idx = tid; idx < VECS; idx += 128u) {
        float4 xw = xp[idx];
        float4 mw = mp[idx];
        uint2 dx = dxp[idx];
        uint2 dm = dmp[idx];
        acc = fma(bf16_round(xw.x * inv_x), as_type<float>(dx.x << 16), acc);
        acc = fma(bf16_round(xw.y * inv_x), as_type<float>(dx.x & 0xFFFF0000u), acc);
        acc = fma(bf16_round(xw.z * inv_x), as_type<float>(dx.y << 16), acc);
        acc = fma(bf16_round(xw.w * inv_x), as_type<float>(dx.y & 0xFFFF0000u), acc);
        acc = fma(bf16_round(mw.x * inv_m), as_type<float>(dm.x << 16), acc);
        acc = fma(bf16_round(mw.y * inv_m), as_type<float>(dm.x & 0xFFFF0000u), acc);
        acc = fma(bf16_round(mw.z * inv_m), as_type<float>(dm.y << 16), acc);
        acc = fma(bf16_round(mw.w * inv_m), as_type<float>(dm.y & 0xFFFF0000u), acc);
    }
    float sa = simd_sum(acc);
    if (lane == 0u) sgs[sg] = sa;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        low[(size_t(i) * p.T + t) * p.R + r] = bf16_round(sgs[0] + sgs[1] + sgs[2] + sgs[3]);
    }
}

// ----------------------------------------------------------------------------
// 5. Parallel Loop Controller Up-Proj (BF16) + Gain/Forget Mix -> ov [N, T, H]
//    Grid: (144, N, T), TG: (128, 1, 1) -> 4 SGs x 4 channels = 16 channels/TG!
//    Saturates all 10 M5 GPU cores (144..432 TGs instead of 1..3 TGs!).
// ----------------------------------------------------------------------------
struct LoopUpNormParams {
    uint T;
    uint H;
    uint R;          // 64
    uint m0;         // 0 or 3
    uint xq_multi;
    uint xq_stride;
    uint nw_multi;   // 1 if norm_w has 3 rows (full layer), 0 if 1 row (sliding or mlp)
    uint want_f32;
    float eps;
};

kernel void inkling2_loop_up_mix_bf16(
    const device float*  low      [[buffer(0)]], // [N, T, R]
    const device ushort* gf_t     [[buffer(1)]], // [4, H, 2, R] bf16 as ushort
    const device float*  mixed    [[buffer(2)]], // [T, xq_stride, H]
    const device float*  messages [[buffer(3)]], // [T, 4, H]
    device float*        ov_out   [[buffer(4)]], // [N, T, H]
    constant LoopUpNormParams& p  [[buffer(5)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint h0 = (tgp.x * 4u + sg) * 4u;
    const uint i  = tgp.y;
    const uint t  = tgp.z;
    const uint H  = p.H;
    if (h0 >= H) return;

    const device float* low_row = low + (size_t(i) * p.T + t) * 64u;
    const float l0 = low_row[lane * 2u + 0u];
    const float l1 = low_row[lane * 2u + 1u];

    const device uint* gfp = reinterpret_cast<const device uint*>(
        gf_t + size_t(p.m0 + i) * H * 128u);
    const device float* xs = mixed + (size_t(t) * p.xq_stride + (p.xq_multi ? i : 0u)) * H;
    const device float* ms = messages + (size_t(t) * 4u + p.m0 + i) * H;
    device float* dst = ov_out + (size_t(i) * p.T + t) * H;

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        const uint h = h0 + c;
        const device uint* g_row = gfp + size_t(h) * 64u;
        const uint gw = g_row[lane];
        const uint fw = g_row[32u + lane];
        float g_acc = fma(l0, as_type<float>(gw << 16), l1 * as_type<float>(gw & 0xFFFF0000u));
        float f_acc = fma(l0, as_type<float>(fw << 16), l1 * as_type<float>(fw & 0xFFFF0000u));
        g_acc = simd_sum(g_acc);
        f_acc = simd_sum(f_acc);
        if (lane == 0u) {
            float gain = metal::precise::tanh(g_acc);
            float forget = metal::precise::tanh(f_acc);
            dst[h] = fma(1.0f - forget, xs[h], gain * ms[h]);
        }
    }
}

// Fast RMSNorm on ov_out [N, T, H] (hot in L2 cache!) -> out_half (+ out_f32 if want_f32)
// Grid: (N, T, 1), TG: (256, 1, 1)
kernel void inkling2_rmsnorm_f32_to_half(
    const device float* ov_in    [[buffer(0)]],
    const device float* norm_w   [[buffer(1)]],
    device half*        out_half [[buffer(2)]],
    device float*       out_f32  [[buffer(3)]],
    constant LoopUpNormParams& p [[buffer(4)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint i = tgp.x;
    const uint t = tgp.y;
    const uint H = p.H;
    const device float* src = ov_in + (size_t(i) * p.T + t) * H;

    threadgroup float sg_red[8];
    float sq = 0.0f;
    for (uint h = tid; h < H; h += 256u) {
        float v = src[h];
        sq = fma(v, v, sq);
    }
    float s = simd_sum(sq);
    if (lane == 0u) sg_red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_red[lane] : 0.0f);
        if (lane == 0u) sg_red[0] = metal::precise::rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_red[0];

    const device float* wr = norm_w + (p.nw_multi ? i : 0u) * H;
    device half*  dst_h = out_half + (size_t(i) * p.T + t) * H;
    device float* dst_f = out_f32  + (size_t(i) * p.T + t) * H;
    for (uint h = tid; h < H; h += 256u) {
        half o = half(src[h] * inv * wr[h]);
        dst_h[h] = o;
        if (p.want_f32) dst_f[h] = float(o);
    }
}

// ----------------------------------------------------------------------------
// 6. Zero-Spill Half4 4-bit & 8-bit Affine Quantized MatVec / MatMul (gs=64)
// Supports arbitrary row slices (row_start, row_count) + out_col_offset so
// looped sliding `in_proj` splits write directly into one contiguous out buffer!
// Grid: (ceil(row_count / 4), ceil(T / 4), 1), Threadgroup: (128, 1, 1) (4 SGs)
// ----------------------------------------------------------------------------
struct QLinearParams {
    uint T;
    uint K;
    uint N_total;       // total rows in out buffer stride
    uint row_start;     // first weight row
    uint row_count;     // number of rows to compute
    uint out_col_offset;// column offset in output buffer
    uint bits;          // 4 or 8
    uint wpr;           // uint32 words per row
    uint gpr;           // groups per row (K / 64)
};

// 32-element 4-bit dot (4 uint32s = uint4) — 0 stack spills!
inline void dot32_q4_1(uint4 w, const device half4* xp0, thread float& d0, thread float& s0) {
    half4 a0 = half4(0.0h), x0 = half4(0.0h);
    #define Q4_1(word, idx0, idx1) { \
        half4 wlo = half4(half(word&15u), half((word>>4u)&15u), half((word>>8u)&15u), half((word>>12u)&15u)); \
        half4 whi = half4(half((word>>16u)&15u), half((word>>20u)&15u), half((word>>24u)&15u), half((word>>28u)&15u)); \
        half4 v0 = xp0[idx0]; x0 += v0; a0 = fma(v0, wlo, a0); \
        half4 v1 = xp0[idx1]; x0 += v1; a0 = fma(v1, whi, a0); \
    }
    Q4_1(w.x, 0, 1); Q4_1(w.y, 2, 3); Q4_1(w.z, 4, 5); Q4_1(w.w, 6, 7);
    #undef Q4_1
    d0 = h4sum(a0); s0 = h4sum(x0);
}

inline void dot32_q4_4(
    uint4 w,
    const device half4* xp0, const device half4* xp1,
    const device half4* xp2, const device half4* xp3,
    uint cnt,
    thread float& d0, thread float& s0,
    thread float& d1, thread float& s1,
    thread float& d2, thread float& s2,
    thread float& d3, thread float& s3
) {
    half4 a0 = 0.0h, x0 = 0.0h, a1 = 0.0h, x1 = 0.0h;
    half4 a2 = 0.0h, x2 = 0.0h, a3 = 0.0h, x3 = 0.0h;
    #define Q4_4(word, idx0, idx1) { \
        half4 wlo = half4(half(word&15u), half((word>>4u)&15u), half((word>>8u)&15u), half((word>>12u)&15u)); \
        half4 whi = half4(half((word>>16u)&15u), half((word>>20u)&15u), half((word>>24u)&15u), half((word>>28u)&15u)); \
        { half4 v = xp0[idx0]; x0 += v; a0 = fma(v, wlo, a0); v = xp0[idx1]; x0 += v; a0 = fma(v, whi, a0); } \
        if (cnt > 1u) { half4 v = xp1[idx0]; x1 += v; a1 = fma(v, wlo, a1); v = xp1[idx1]; x1 += v; a1 = fma(v, whi, a1); } \
        if (cnt > 2u) { half4 v = xp2[idx0]; x2 += v; a2 = fma(v, wlo, a2); v = xp2[idx1]; x2 += v; a2 = fma(v, whi, a2); } \
        if (cnt > 3u) { half4 v = xp3[idx0]; x3 += v; a3 = fma(v, wlo, a3); v = xp3[idx1]; x3 += v; a3 = fma(v, whi, a3); } \
    }
    Q4_4(w.x, 0, 1); Q4_4(w.y, 2, 3); Q4_4(w.z, 4, 5); Q4_4(w.w, 6, 7);
    #undef Q4_4
    d0 = h4sum(a0); s0 = h4sum(x0);
    d1 = h4sum(a1); s1 = h4sum(x1);
    d2 = h4sum(a2); s2 = h4sum(x2);
    d3 = h4sum(a3); s3 = h4sum(x3);
}

// 8-token 4-bit single-read dot (zero weight re-reads for T=5..8 & DFlash2 L=8!)
inline void dot32_q4_8(
    uint4 w,
    const device half4* xp0, const device half4* xp1, const device half4* xp2, const device half4* xp3,
    const device half4* xp4, const device half4* xp5, const device half4* xp6, const device half4* xp7,
    uint cnt,
    thread float& d0, thread float& s0, thread float& d1, thread float& s1,
    thread float& d2, thread float& s2, thread float& d3, thread float& s3,
    thread float& d4, thread float& s4, thread float& d5, thread float& s5,
    thread float& d6, thread float& s6, thread float& d7, thread float& s7
) {
    half4 a0=0.0h, x0=0.0h, a1=0.0h, x1=0.0h, a2=0.0h, x2=0.0h, a3=0.0h, x3=0.0h;
    half4 a4=0.0h, x4=0.0h, a5=0.0h, x5=0.0h, a6=0.0h, x6=0.0h, a7=0.0h, x7=0.0h;
    #define Q4_8(word, idx0, idx1) { \
        half4 wlo = half4(half(word&15u), half((word>>4u)&15u), half((word>>8u)&15u), half((word>>12u)&15u)); \
        half4 whi = half4(half((word>>16u)&15u), half((word>>20u)&15u), half((word>>24u)&15u), half((word>>28u)&15u)); \
        { half4 v=xp0[idx0]; x0+=v; a0=fma(v,wlo,a0); v=xp0[idx1]; x0+=v; a0=fma(v,whi,a0); } \
        { half4 v=xp1[idx0]; x1+=v; a1=fma(v,wlo,a1); v=xp1[idx1]; x1+=v; a1=fma(v,whi,a1); } \
        { half4 v=xp2[idx0]; x2+=v; a2=fma(v,wlo,a2); v=xp2[idx1]; x2+=v; a2=fma(v,whi,a2); } \
        { half4 v=xp3[idx0]; x3+=v; a3=fma(v,wlo,a3); v=xp3[idx1]; x3+=v; a3=fma(v,whi,a3); } \
        { half4 v=xp4[idx0]; x4+=v; a4=fma(v,wlo,a4); v=xp4[idx1]; x4+=v; a4=fma(v,whi,a4); } \
        if (cnt > 5u) { half4 v=xp5[idx0]; x5+=v; a5=fma(v,wlo,a5); v=xp5[idx1]; x5+=v; a5=fma(v,whi,a5); } \
        if (cnt > 6u) { half4 v=xp6[idx0]; x6+=v; a6=fma(v,wlo,a6); v=xp6[idx1]; x6+=v; a6=fma(v,whi,a6); } \
        if (cnt > 7u) { half4 v=xp7[idx0]; x7+=v; a7=fma(v,wlo,a7); v=xp7[idx1]; x7+=v; a7=fma(v,whi,a7); } \
    }
    Q4_8(w.x, 0, 1); Q4_8(w.y, 2, 3); Q4_8(w.z, 4, 5); Q4_8(w.w, 6, 7);
    #undef Q4_8
    d0=h4sum(a0); s0=h4sum(x0); d1=h4sum(a1); s1=h4sum(x1);
    d2=h4sum(a2); s2=h4sum(x2); d3=h4sum(a3); s3=h4sum(x3);
    d4=h4sum(a4); s4=h4sum(x4); d5=h4sum(a5); s5=h4sum(x5);
    d6=h4sum(a6); s6=h4sum(x6); d7=h4sum(a7); s7=h4sum(x7);
}

// 32-element 8-bit dot (8 uint32s = 2 uint4s)
inline void dot32_q8_1(uint4 w0, uint4 w1, const device half4* xp0, thread float& d0, thread float& s0) {
    half4 a0 = half4(0.0h), x0 = half4(0.0h);
    #define Q8_1(word, idx) { \
        half4 wv = half4(half(word&255u), half((word>>8u)&255u), half((word>>16u)&255u), half((word>>24u)&255u)); \
        half4 v = xp0[idx]; x0 += v; a0 = fma(v, wv, a0); \
    }
    Q8_1(w0.x, 0); Q8_1(w0.y, 1); Q8_1(w0.z, 2); Q8_1(w0.w, 3);
    Q8_1(w1.x, 4); Q8_1(w1.y, 5); Q8_1(w1.z, 6); Q8_1(w1.w, 7);
    #undef Q8_1
    d0 = h4sum(a0); s0 = h4sum(x0);
}

// 8-lane subgroup QLinear: 4 rows per SG x 4 SGs = 16 rows per 128-thread TG!
// Supports up to 8 tokens per single weight-read pass (T=1, 2..4, 5..8)!
kernel void inkling2_qlinear(
    const device half*  x      [[buffer(0)]],
    const device uint*  weight [[buffer(1)]],
    const device half*  scales [[buffer(2)]],
    const device half*  biases [[buffer(3)]],
    device half*        out    [[buffer(4)]],
    constant QLinearParams& p  [[buffer(5)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint sub_id = lane >> 3;   // 0..3 (4 rows per SG)
    const uint sub_l  = lane & 7u;   // 0..7 (8 lanes per row)
    const uint local_row = tgp.x * 16u + sg * 4u + sub_id;
    if (local_row >= p.row_count) return;
    const uint w_row = p.row_start + local_row;
    const uint t0 = tgp.y * 8u;
    if (t0 >= p.T) return;
    const uint cnt = min(8u, p.T - t0);

    const uint HGROUPS = p.K >> 5;
    const uint K_H4 = p.K >> 2;

    const device uint*  wp = weight + size_t(w_row) * p.wpr;
    const device half*  sp = scales + size_t(w_row) * p.gpr;
    const device half*  bp = biases + size_t(w_row) * p.gpr;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    if (cnt == 1u) {
        const device half4* xp0 = x4 + size_t(t0) * K_H4;
        float acc0 = 0.0f;
        const device uint4* wp4 = reinterpret_cast<const device uint4*>(wp);
        if (p.bits == 4u) {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                float d0, s0;
                dot32_q4_1(wp4[hg], xp0 + hg * 8u, d0, s0);
                acc0 = fma(float(sp[grp]), d0, fma(float(bp[grp]), s0, acc0));
            }
        } else {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                float d0, s0;
                dot32_q8_1(wp4[hg * 2u], wp4[hg * 2u + 1u], xp0 + hg * 8u, d0, s0);
                acc0 = fma(float(sp[grp]), d0, fma(float(bp[grp]), s0, acc0));
            }
        }
        float tot0 = sub8_sum(acc0);
        if (sub_l == 0u) out[size_t(t0) * p.N_total + p.out_col_offset + local_row] = half(tot0);
    } else if (cnt <= 4u) {
        const device half4* xp0 = x4 + size_t(t0) * K_H4;
        const device half4* xp1 = (cnt > 1u) ? (x4 + size_t(t0 + 1u) * K_H4) : xp0;
        const device half4* xp2 = (cnt > 2u) ? (x4 + size_t(t0 + 2u) * K_H4) : xp0;
        const device half4* xp3 = (cnt > 3u) ? (x4 + size_t(t0 + 3u) * K_H4) : xp0;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const device uint4* wp4 = reinterpret_cast<const device uint4*>(wp);
        if (p.bits == 4u) {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                const float sc = float(sp[grp]), bi = float(bp[grp]);
                float d0, s0, d1, s1, d2, s2, d3, s3;
                dot32_q4_4(wp4[hg], xp0 + hg*8u, xp1 + hg*8u, xp2 + hg*8u, xp3 + hg*8u, cnt,
                           d0, s0, d1, s1, d2, s2, d3, s3);
                acc0 = fma(sc, d0, fma(bi, s0, acc0));
                if (cnt > 1u) acc1 = fma(sc, d1, fma(bi, s1, acc1));
                if (cnt > 2u) acc2 = fma(sc, d2, fma(bi, s2, acc2));
                if (cnt > 3u) acc3 = fma(sc, d3, fma(bi, s3, acc3));
            }
        } else {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                const float sc = float(sp[grp]), bi = float(bp[grp]);
                uint4 w0 = wp4[hg * 2u], w1 = wp4[hg * 2u + 1u];
                float d0, s0;
                dot32_q8_1(w0, w1, xp0 + hg*8u, d0, s0); acc0 = fma(sc, d0, fma(bi, s0, acc0));
                if (cnt > 1u) { dot32_q8_1(w0, w1, xp1 + hg*8u, d0, s0); acc1 = fma(sc, d0, fma(bi, s0, acc1)); }
                if (cnt > 2u) { dot32_q8_1(w0, w1, xp2 + hg*8u, d0, s0); acc2 = fma(sc, d0, fma(bi, s0, acc2)); }
                if (cnt > 3u) { dot32_q8_1(w0, w1, xp3 + hg*8u, d0, s0); acc3 = fma(sc, d0, fma(bi, s0, acc3)); }
            }
        }
        float t0v = sub8_sum(acc0);
        float t1v = (cnt > 1u) ? sub8_sum(acc1) : 0.0f;
        float t2v = (cnt > 2u) ? sub8_sum(acc2) : 0.0f;
        float t3v = (cnt > 3u) ? sub8_sum(acc3) : 0.0f;
        if (sub_l == 0u) {
            out[size_t(t0) * p.N_total + p.out_col_offset + local_row] = half(t0v);
            if (cnt > 1u) out[size_t(t0 + 1u) * p.N_total + p.out_col_offset + local_row] = half(t1v);
            if (cnt > 2u) out[size_t(t0 + 2u) * p.N_total + p.out_col_offset + local_row] = half(t2v);
            if (cnt > 3u) out[size_t(t0 + 3u) * p.N_total + p.out_col_offset + local_row] = half(t3v);
        }
    } else {
        // 5..8 tokens in ONE single weight-read pass!
        const device half4* xp0 = x4 + size_t(t0 + 0u) * K_H4;
        const device half4* xp1 = x4 + size_t(t0 + 1u) * K_H4;
        const device half4* xp2 = x4 + size_t(t0 + 2u) * K_H4;
        const device half4* xp3 = x4 + size_t(t0 + 3u) * K_H4;
        const device half4* xp4 = x4 + size_t(t0 + 4u) * K_H4;
        const device half4* xp5 = (cnt > 5u) ? (x4 + size_t(t0 + 5u) * K_H4) : xp0;
        const device half4* xp6 = (cnt > 6u) ? (x4 + size_t(t0 + 6u) * K_H4) : xp0;
        const device half4* xp7 = (cnt > 7u) ? (x4 + size_t(t0 + 7u) * K_H4) : xp0;
        float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
        const device uint4* wp4 = reinterpret_cast<const device uint4*>(wp);
        if (p.bits == 4u) {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                const float sc = float(sp[grp]), bi = float(bp[grp]);
                float d0,s0,d1,s1,d2,s2,d3,s3,d4,s4,d5,s5,d6,s6,d7,s7;
                dot32_q4_8(wp4[hg], xp0+hg*8u, xp1+hg*8u, xp2+hg*8u, xp3+hg*8u,
                           xp4+hg*8u, xp5+hg*8u, xp6+hg*8u, xp7+hg*8u, cnt,
                           d0,s0,d1,s1,d2,s2,d3,s3,d4,s4,d5,s5,d6,s6,d7,s7);
                a0 = fma(sc, d0, fma(bi, s0, a0)); a1 = fma(sc, d1, fma(bi, s1, a1));
                a2 = fma(sc, d2, fma(bi, s2, a2)); a3 = fma(sc, d3, fma(bi, s3, a3));
                a4 = fma(sc, d4, fma(bi, s4, a4));
                if (cnt > 5u) a5 = fma(sc, d5, fma(bi, s5, a5));
                if (cnt > 6u) a6 = fma(sc, d6, fma(bi, s6, a6));
                if (cnt > 7u) a7 = fma(sc, d7, fma(bi, s7, a7));
            }
        } else {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                const float sc = float(sp[grp]), bi = float(bp[grp]);
                uint4 w0 = wp4[hg * 2u], w1 = wp4[hg * 2u + 1u];
                float d0, s0;
                dot32_q8_1(w0, w1, xp0+hg*8u, d0, s0); a0 = fma(sc, d0, fma(bi, s0, a0));
                dot32_q8_1(w0, w1, xp1+hg*8u, d0, s0); a1 = fma(sc, d0, fma(bi, s0, a1));
                dot32_q8_1(w0, w1, xp2+hg*8u, d0, s0); a2 = fma(sc, d0, fma(bi, s0, a2));
                dot32_q8_1(w0, w1, xp3+hg*8u, d0, s0); a3 = fma(sc, d0, fma(bi, s0, a3));
                dot32_q8_1(w0, w1, xp4+hg*8u, d0, s0); a4 = fma(sc, d0, fma(bi, s0, a4));
                if (cnt > 5u) { dot32_q8_1(w0, w1, xp5+hg*8u, d0, s0); a5 = fma(sc, d0, fma(bi, s0, a5)); }
                if (cnt > 6u) { dot32_q8_1(w0, w1, xp6+hg*8u, d0, s0); a6 = fma(sc, d0, fma(bi, s0, a6)); }
                if (cnt > 7u) { dot32_q8_1(w0, w1, xp7+hg*8u, d0, s0); a7 = fma(sc, d0, fma(bi, s0, a7)); }
            }
        }
        float v0=sub8_sum(a0), v1=sub8_sum(a1), v2=sub8_sum(a2), v3=sub8_sum(a3), v4=sub8_sum(a4);
        float v5=(cnt>5u)?sub8_sum(a5):0, v6=(cnt>6u)?sub8_sum(a6):0, v7=(cnt>7u)?sub8_sum(a7):0;
        if (sub_l == 0u) {
            out[size_t(t0+0u)*p.N_total + p.out_col_offset + local_row] = half(v0);
            out[size_t(t0+1u)*p.N_total + p.out_col_offset + local_row] = half(v1);
            out[size_t(t0+2u)*p.N_total + p.out_col_offset + local_row] = half(v2);
            out[size_t(t0+3u)*p.N_total + p.out_col_offset + local_row] = half(v3);
            out[size_t(t0+4u)*p.N_total + p.out_col_offset + local_row] = half(v4);
            if (cnt > 5u) out[size_t(t0+5u)*p.N_total + p.out_col_offset + local_row] = half(v5);
            if (cnt > 6u) out[size_t(t0+6u)*p.N_total + p.out_col_offset + local_row] = half(v6);
            if (cnt > 7u) out[size_t(t0+7u)*p.N_total + p.out_col_offset + local_row] = half(v7);
        }
    }
}

// 6b. Fused Looped Sliding in_proj: ONE launch reads xq/xk/xv based on output row!
// Supports up to 8 tokens per single weight-read pass!
kernel void inkling2_qlinear_looped_inproj(
    const device half*  xqkv   [[buffer(0)]], // [3, T, H]
    const device uint*  weight [[buffer(1)]],
    const device half*  scales [[buffer(2)]],
    const device half*  biases [[buffer(3)]],
    device half*        out    [[buffer(4)]], // [T, 8600]
    constant QLinearParams& p  [[buffer(5)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row = tgp.x * 16u + sg * 4u + sub_id;
    if (row >= p.row_count) return;
    const uint t0 = tgp.y * 8u;
    if (t0 >= p.T) return;
    const uint cnt = min(8u, p.T - t0);

    const uint stream = (row < 3072u || row >= 5120u) ? 0u : ((row < 4096u) ? 1u : 2u);
    const uint HGROUPS = p.K >> 5;
    const uint K_H4 = p.K >> 2;

    const device uint*  wp = weight + size_t(row) * p.wpr;
    const device half*  sp = scales + size_t(row) * p.gpr;
    const device half*  bp = biases + size_t(row) * p.gpr;
    const device half4* x4 = reinterpret_cast<const device half4*>(xqkv + size_t(stream) * p.T * p.K);

    if (cnt == 1u) {
        const device half4* xp0 = x4 + size_t(t0) * K_H4;
        float acc0 = 0.0f;
        const device uint4* wp4 = reinterpret_cast<const device uint4*>(wp);
        if (p.bits == 4u) {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                float d0, s0;
                dot32_q4_1(wp4[hg], xp0 + hg * 8u, d0, s0);
                acc0 = fma(float(sp[grp]), d0, fma(float(bp[grp]), s0, acc0));
            }
        } else {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                float d0, s0;
                dot32_q8_1(wp4[hg * 2u], wp4[hg * 2u + 1u], xp0 + hg * 8u, d0, s0);
                acc0 = fma(float(sp[grp]), d0, fma(float(bp[grp]), s0, acc0));
            }
        }
        float tot0 = sub8_sum(acc0);
        if (sub_l == 0u) out[size_t(t0) * p.N_total + row] = half(tot0);
    } else if (cnt <= 4u) {
        const device half4* xp0 = x4 + size_t(t0) * K_H4;
        const device half4* xp1 = (cnt > 1u) ? (x4 + size_t(t0 + 1u) * K_H4) : xp0;
        const device half4* xp2 = (cnt > 2u) ? (x4 + size_t(t0 + 2u) * K_H4) : xp0;
        const device half4* xp3 = (cnt > 3u) ? (x4 + size_t(t0 + 3u) * K_H4) : xp0;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const device uint4* wp4 = reinterpret_cast<const device uint4*>(wp);
        if (p.bits == 4u) {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                const float sc = float(sp[grp]), bi = float(bp[grp]);
                float d0, s0, d1, s1, d2, s2, d3, s3;
                dot32_q4_4(wp4[hg], xp0 + hg*8u, xp1 + hg*8u, xp2 + hg*8u, xp3 + hg*8u, cnt,
                           d0, s0, d1, s1, d2, s2, d3, s3);
                acc0 = fma(sc, d0, fma(bi, s0, acc0));
                if (cnt > 1u) acc1 = fma(sc, d1, fma(bi, s1, acc1));
                if (cnt > 2u) acc2 = fma(sc, d2, fma(bi, s2, acc2));
                if (cnt > 3u) acc3 = fma(sc, d3, fma(bi, s3, acc3));
            }
        } else {
            for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
                const uint grp = hg >> 1;
                const float sc = float(sp[grp]), bi = float(bp[grp]);
                uint4 w0 = wp4[hg * 2u], w1 = wp4[hg * 2u + 1u];
                float d0, s0;
                dot32_q8_1(w0, w1, xp0 + hg*8u, d0, s0); acc0 = fma(sc, d0, fma(bi, s0, acc0));
                if (cnt > 1u) { dot32_q8_1(w0, w1, xp1 + hg*8u, d0, s0); acc1 = fma(sc, d0, fma(bi, s0, acc1)); }
                if (cnt > 2u) { dot32_q8_1(w0, w1, xp2 + hg*8u, d0, s0); acc2 = fma(sc, d0, fma(bi, s0, acc2)); }
                if (cnt > 3u) { dot32_q8_1(w0, w1, xp3 + hg*8u, d0, s0); acc3 = fma(sc, d0, fma(bi, s0, acc3)); }
            }
        }
        float t0v = sub8_sum(acc0);
        float t1v = (cnt > 1u) ? sub8_sum(acc1) : 0.0f;
        float t2v = (cnt > 2u) ? sub8_sum(acc2) : 0.0f;
        float t3v = (cnt > 3u) ? sub8_sum(acc3) : 0.0f;
        if (sub_l == 0u) {
            out[size_t(t0) * p.N_total + row] = half(t0v);
            if (cnt > 1u) out[size_t(t0 + 1u) * p.N_total + row] = half(t1v);
            if (cnt > 2u) out[size_t(t0 + 2u) * p.N_total + row] = half(t2v);
            if (cnt > 3u) out[size_t(t0 + 3u) * p.N_total + row] = half(t3v);
        }
    } else {
        const device half4* xp0 = x4 + size_t(t0 + 0u) * K_H4;
        const device half4* xp1 = x4 + size_t(t0 + 1u) * K_H4;
        const device half4* xp2 = x4 + size_t(t0 + 2u) * K_H4;
        const device half4* xp3 = x4 + size_t(t0 + 3u) * K_H4;
        const device half4* xp4 = x4 + size_t(t0 + 4u) * K_H4;
        const device half4* xp5 = (cnt > 5u) ? (x4 + size_t(t0 + 5u) * K_H4) : xp0;
        const device half4* xp6 = (cnt > 6u) ? (x4 + size_t(t0 + 6u) * K_H4) : xp0;
        const device half4* xp7 = (cnt > 7u) ? (x4 + size_t(t0 + 7u) * K_H4) : xp0;
        float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
        const device uint4* wp4 = reinterpret_cast<const device uint4*>(wp);
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0,s0,d1,s1,d2,s2,d3,s3,d4,s4,d5,s5,d6,s6,d7,s7;
            dot32_q4_8(wp4[hg], xp0+hg*8u, xp1+hg*8u, xp2+hg*8u, xp3+hg*8u,
                       xp4+hg*8u, xp5+hg*8u, xp6+hg*8u, xp7+hg*8u, cnt,
                       d0,s0,d1,s1,d2,s2,d3,s3,d4,s4,d5,s5,d6,s6,d7,s7);
            a0=fma(sc,d0,fma(bi,s0,a0)); a1=fma(sc,d1,fma(bi,s1,a1));
            a2=fma(sc,d2,fma(bi,s2,a2)); a3=fma(sc,d3,fma(bi,s3,a3));
            a4=fma(sc,d4,fma(bi,s4,a4));
            if (cnt > 5u) a5=fma(sc,d5,fma(bi,s5,a5));
            if (cnt > 6u) a6=fma(sc,d6,fma(bi,s6,a6));
            if (cnt > 7u) a7=fma(sc,d7,fma(bi,s7,a7));
        }
        float v0=sub8_sum(a0), v1=sub8_sum(a1), v2=sub8_sum(a2), v3=sub8_sum(a3), v4=sub8_sum(a4);
        float v5=(cnt>5u)?sub8_sum(a5):0, v6=(cnt>6u)?sub8_sum(a6):0, v7=(cnt>7u)?sub8_sum(a7):0;
        if (sub_l == 0u) {
            out[size_t(t0+0u)*p.N_total+row]=half(v0); out[size_t(t0+1u)*p.N_total+row]=half(v1);
            out[size_t(t0+2u)*p.N_total+row]=half(v2); out[size_t(t0+3u)*p.N_total+row]=half(v3);
            out[size_t(t0+4u)*p.N_total+row]=half(v4);
            if (cnt > 5u) out[size_t(t0+5u)*p.N_total+row]=half(v5);
            if (cnt > 6u) out[size_t(t0+6u)*p.N_total+row]=half(v6);
            if (cnt > 7u) out[size_t(t0+7u)*p.N_total+row]=half(v7);
        }
    }
}

// ----------------------------------------------------------------------------
// 6c. Apple M5 Hardware simdgroup_matrix 4-bit QMM (T = 2..8 in ONE weight pass!)
//     Tile: BM=8 (up to 8 tokens), BN=32 (4 SGs x 8 rows), BK=64 (1 quant group!)
//     TG mem: 5.7 KB -> max occupancy, ZERO register spills, 100% coalesced!
//     Grid: (ceil(row_count / 32), ceil(T / 8), 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void inkling2_q4_sgmm(
    const device half*  x      [[buffer(0)]],
    const device uint*  weight [[buffer(1)]],
    const device half*  scales [[buffer(2)]],
    const device half*  biases [[buffer(3)]],
    device half*        out    [[buffer(4)]],
    constant QLinearParams& p  [[buffer(5)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint n0 = tgp.x * 32u;
    const uint t0 = tgp.y * 8u;
    if (n0 >= p.row_count || t0 >= p.T) return;
    const uint cnt = min(8u, p.T - t0);
    const uint n_rem = min(32u, p.row_count - n0);

    constexpr uint LDX = 72u; // padded from 64 to avoid bank conflicts
    constexpr uint LDW = 72u;
    threadgroup half  Xs[8 * LDX];
    threadgroup half  Ws[32 * LDW];
    threadgroup float Os[4 * 64];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_groups = p.K >> 6; // K / 64
    const uint my_r  = tid >> 2;    // 0..31 (row in BN=32)
    const uint my_q  = tid & 3u;    // 0..3  (4 threads per row -> 2 uint32s = 16 weights each!)
    const uint xt    = tid >> 4;    // 0..7  (token in BM=8)
    const uint xcol4 = (tid & 15u) * 4u; // 0..60 step 4

    const bool r_valid = my_r < n_rem;
    const uint w_row = p.row_start + n0 + (r_valid ? my_r : 0u);
    const device uint2* w_row_ptr = reinterpret_cast<const device uint2*>(weight + size_t(w_row) * p.wpr);
    const device half*  s_row_ptr = scales + size_t(w_row) * p.gpr;
    const device half*  b_row_ptr = biases + size_t(w_row) * p.gpr;

    for (uint grp = 0u; grp < n_groups; ++grp) {
        const uint k0 = grp * 64u;
        // Cooperative load Xs[8, 64] (1 half4 per thread)
        if (xt < cnt) {
            half4 xv = *reinterpret_cast<const device half4*>(x + size_t(t0 + xt) * p.K + k0 + xcol4);
            Xs[xt * LDX + xcol4 + 0u] = xv.x;
            Xs[xt * LDX + xcol4 + 1u] = xv.y;
            Xs[xt * LDX + xcol4 + 2u] = xv.z;
            Xs[xt * LDX + xcol4 + 3u] = xv.w;
        } else {
            Xs[xt * LDX + xcol4 + 0u] = 0.0h;
            Xs[xt * LDX + xcol4 + 1u] = 0.0h;
            Xs[xt * LDX + xcol4 + 2u] = 0.0h;
            Xs[xt * LDX + xcol4 + 3u] = 0.0h;
        }

        // Cooperative load & dequantize Ws[32, 64] (1 uint2 = 16 4-bit weights per thread!)
        threadgroup half* wd = Ws + my_r * LDW + my_q * 16u;
        if (r_valid) {
            const half sc = s_row_ptr[grp];
            const half bi = b_row_ptr[grp];
            const uint2 packed = w_row_ptr[grp * 4u + my_q];
            uint w0 = packed.x, w1 = packed.y;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                wd[j]      = fma(sc, half((w0 >> (j * 4u)) & 15u), bi);
                wd[8u + j] = fma(sc, half((w1 >> (j * 4u)) & 15u), bi);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) wd[j] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware 8x8 MMA across BK=64 (8 steps of 8!)
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A, B;
            simdgroup_load(A, Xs + kk, LDX);
            simdgroup_load(B, Ws + sg * 8u * LDW + kk, LDW, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, A, B, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store SG's 8x8 result [t in 0..7, r in 0..7] via threadgroup staging
    threadgroup float* os = Os + sg * 64u;
    simdgroup_store(acc, os, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 32 lanes write 64 elements (2 each)
    for (uint e = lane; e < 64u; e += 32u) {
        const uint ti = e >> 3;
        const uint ri = e & 7u;
        const uint lr = n0 + sg * 8u + ri;
        if (ti < cnt && lr < p.row_count) {
            out[size_t(t0 + ti) * p.N_total + p.out_col_offset + lr] = half(os[e]);
        }
    }
}

struct LmHeadParams {
    uint T;
    uint K;               // 2304
    uint unpadded_vocab;  // 200058
    uint bits;            // 4 or 8
    uint wpr;
    uint gpr;
    float softcap;        // 30.0
    uint only_last_token; // 1 during prefill (only compute logits for token T-1!)
};

// 6d. Apple M5 Hardware simdgroup_matrix 4-bit LM Head (T = 2..8 in ONE pass!)
kernel void inkling2_lm_head_q4_sgmm(
    const device half*  h_in    [[buffer(0)]],
    const device uint*  weight  [[buffer(1)]],
    const device half*  scales  [[buffer(2)]],
    const device half*  biases  [[buffer(3)]],
    device float*       logits  [[buffer(4)]],
    constant LmHeadParams& p    [[buffer(5)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint n0 = tgp.x * 32u;
    const uint t0 = tgp.y * 8u;
    if (n0 >= p.unpadded_vocab || t0 >= p.T) return;
    const uint cnt = min(8u, p.T - t0);
    const uint n_rem = min(32u, p.unpadded_vocab - n0);

    constexpr uint LDX = 72u;
    constexpr uint LDW = 72u;
    threadgroup half  Xs[8 * LDX];
    threadgroup half  Ws[32 * LDW];
    threadgroup float Os[4 * 64];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_groups = p.K >> 6;
    const uint my_r  = tid >> 2;
    const uint my_q  = tid & 3u;
    const uint xt    = tid >> 4;
    const uint xcol4 = (tid & 15u) * 4u;

    const bool r_valid = my_r < n_rem;
    const uint w_row = n0 + (r_valid ? my_r : 0u);
    const device uint2* w_row_ptr = reinterpret_cast<const device uint2*>(weight + size_t(w_row) * p.wpr);
    const device half*  s_row_ptr = scales + size_t(w_row) * p.gpr;
    const device half*  b_row_ptr = biases + size_t(w_row) * p.gpr;

    for (uint grp = 0u; grp < n_groups; ++grp) {
        const uint k0 = grp * 64u;
        if (xt < cnt) {
            half4 xv = *reinterpret_cast<const device half4*>(h_in + size_t(t0 + xt) * p.K + k0 + xcol4);
            Xs[xt * LDX + xcol4 + 0u] = xv.x; Xs[xt * LDX + xcol4 + 1u] = xv.y;
            Xs[xt * LDX + xcol4 + 2u] = xv.z; Xs[xt * LDX + xcol4 + 3u] = xv.w;
        } else {
            Xs[xt * LDX + xcol4 + 0u] = 0.0h; Xs[xt * LDX + xcol4 + 1u] = 0.0h;
            Xs[xt * LDX + xcol4 + 2u] = 0.0h; Xs[xt * LDX + xcol4 + 3u] = 0.0h;
        }

        threadgroup half* wd = Ws + my_r * LDW + my_q * 16u;
        if (r_valid) {
            const half sc = s_row_ptr[grp];
            const half bi = b_row_ptr[grp];
            const uint2 packed = w_row_ptr[grp * 4u + my_q];
            uint w0 = packed.x, w1 = packed.y;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                wd[j]      = fma(sc, half((w0 >> (j * 4u)) & 15u), bi);
                wd[8u + j] = fma(sc, half((w1 >> (j * 4u)) & 15u), bi);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) wd[j] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A, B;
            simdgroup_load(A, Xs + kk, LDX);
            simdgroup_load(B, Ws + sg * 8u * LDW + kk, LDW, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, A, B, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* os = Os + sg * 64u;
    simdgroup_store(acc, os, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float cap = p.softcap;
    for (uint e = lane; e < 64u; e += 32u) {
        const uint ti = e >> 3;
        const uint ri = e & 7u;
        const uint lr = n0 + sg * 8u + ri;
        if (ti < cnt && lr < p.unpadded_vocab) {
            float v = os[e];
            logits[size_t(t0 + ti) * p.unpadded_vocab + lr] = (cap > 0.0f) ? (metal::precise::tanh(v / cap) * cap) : v;
        }
    }
}

// 6e. FUSED 4-bit simdgroup_matrix LM Head + Per-Block Top-8 Extraction for DFlash2 (512 TGs, BN=32)!
// Keeps TG mem at 5.7 KB (100% max M5 occupancy!) while eliminating 3.2-5.6 MiB logitsBuf round-trip!
// Grid: (512, 1, 1), TG: (128, 1, 1) -> writes directly to blk_vals[P, 512, 8] & blk_ids[P, 512, 8] (=4096 cands)!
kernel void inkling2_lm_head_q4_sgmm_topk16(
    const device half*  h_in     [[buffer(0)]], // [P, 2304]
    const device uint*  weight   [[buffer(1)]],
    const device half*  scales   [[buffer(2)]],
    const device half*  biases   [[buffer(3)]],
    device float*       blk_vals [[buffer(4)]], // [P, 512, 8] = [P, 4096]
    device int*         blk_ids  [[buffer(5)]], // [P, 512, 8] = [P, 4096]
    constant LmHeadParams& p     [[buffer(6)]],
    uint  blk  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint cnt = min(8u, p.T);
    const uint total_tiles = (p.unpadded_vocab + 31u) >> 5;
    const uint tiles_per_blk = (total_tiles + 511u) >> 9;
    const uint tile_lo = blk * tiles_per_blk;
    const uint tile_hi = min(total_tiles, tile_lo + tiles_per_blk);

    constexpr uint LDX = 72u;
    constexpr uint LDW = 72u;
    threadgroup half  Xs[8 * LDX];
    threadgroup half  Ws[32 * LDW];
    threadgroup float Os[4 * 64];
    threadgroup float top_v[8][8];
    threadgroup int   top_i[8][8];
    threadgroup float min_v[8];
    threadgroup uint  min_idx[8];

    if (tid < 64u) {
        top_v[tid >> 3][tid & 7u] = -INFINITY;
        top_i[tid >> 3][tid & 7u] = -1;
    }
    if (tid < 8u) {
        min_v[tid] = -INFINITY;
        min_idx[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_groups = p.K >> 6;
    const uint my_r  = tid >> 2;
    const uint my_q  = tid & 3u;
    const uint xt    = tid >> 4;
    const uint xcol4 = (tid & 15u) * 4u;
    const float cap  = p.softcap;

    for (uint tile = tile_lo; tile < tile_hi; ++tile) {
        const uint n0 = tile * 32u;
        const bool rv = (n0 + my_r) < p.unpadded_vocab;
        const uint wr = rv ? (n0 + my_r) : 0u;
        const device uint2* wp = reinterpret_cast<const device uint2*>(weight + size_t(wr) * p.wpr);
        const device half*  sp = scales + size_t(wr) * p.gpr;
        const device half*  bp = biases + size_t(wr) * p.gpr;

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint grp = 0u; grp < n_groups; ++grp) {
            const uint k0 = grp * 64u;
            if (xt < cnt) {
                half4 xv = *reinterpret_cast<const device half4*>(h_in + size_t(xt) * p.K + k0 + xcol4);
                Xs[xt * LDX + xcol4 + 0u] = xv.x; Xs[xt * LDX + xcol4 + 1u] = xv.y;
                Xs[xt * LDX + xcol4 + 2u] = xv.z; Xs[xt * LDX + xcol4 + 3u] = xv.w;
            } else {
                Xs[xt * LDX + xcol4 + 0u] = 0.0h; Xs[xt * LDX + xcol4 + 1u] = 0.0h;
                Xs[xt * LDX + xcol4 + 2u] = 0.0h; Xs[xt * LDX + xcol4 + 3u] = 0.0h;
            }

            threadgroup half* wd = Ws + my_r * LDW + my_q * 16u;
            if (rv) {
                const half sc = sp[grp], bi = bp[grp];
                const uint2 pk = wp[grp * 4u + my_q];
                uint w0 = pk.x, w1 = pk.y;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    wd[j]      = fma(sc, half((w0 >> (j * 4u)) & 15u), bi);
                    wd[8u + j] = fma(sc, half((w1 >> (j * 4u)) & 15u), bi);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) wd[j] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 A, B;
                simdgroup_load(A, Xs + kk, LDX);
                simdgroup_load(B, Ws + sg * 8u * LDW + kk, LDW, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, A, B, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, Os + sg * 64u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint lr = n0 + lane;
        const bool col_valid = lr < p.unpadded_vocab;
        const uint os_col_base = (lane >> 3) * 64u + (lane & 7u);
        for (uint ti = sg; ti < cnt; ti += 4u) {
            float v = col_valid ? Os[os_col_base + ti * 8u] : -INFINITY;
            if (cap > 0.0f && col_valid) v = metal::precise::tanh(v / cap) * cap;

            float cur_min = min_v[ti];
            uint  cur_midx = min_idx[ti];
            float tmax = simd_max(v);
            while (tmax > cur_min) {
                uint win = simd_min((v == tmax) ? lane : 32u);
                if (lane == 0u) {
                    top_v[ti][cur_midx] = tmax;
                    top_i[ti][cur_midx] = int(n0 + win);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float sv = (lane < 8u) ? top_v[ti][lane] : INFINITY;
                cur_min = simd_min(sv);
                cur_midx = simd_min((lane < 8u && sv == cur_min) ? lane : 8u);
                if (lane == win) v = -INFINITY;
                tmax = simd_max(v);
            }
            if (lane == 0u) {
                min_v[ti] = cur_min;
                min_idx[ti] = cur_midx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint ti = sg; ti < cnt; ti += 4u) {
        if (lane < 8u) {
            const size_t dst = (size_t(ti) * 512u + blk) * 8u + lane;
            blk_vals[dst] = top_v[ti][lane];
            blk_ids[dst]  = top_i[ti][lane];
        }
    }
}

#if __METAL_VERSION__ >= 400
// 6g. Apple M5 Metal 4 Hardware Neural Accelerator (`mpp::tensor_ops::matmul2d`) 4-bit Prefill!
// Fuses 4-bit affine (gs=64) dequantization into 8 KB threadgroup Ws[64x64] directly feeding
// M5's dedicated Neural Accelerator 64x64x64 cooperative matmul2d (0 extra DRAM weight writes!)
// Grid: (ceil(row_count / 64), ceil(T / 64), 1), TG: (128, 1, 1)
kernel void inkling2_q4_mpp_prefill(
    device half*            x      [[buffer(0)]], // [T, K]
    const device uint*      weight [[buffer(1)]], // [N, K/8]
    const device half*      scales [[buffer(2)]], // [N, K/64]
    const device half*      biases [[buffer(3)]], // [N, K/64]
    device half*            out    [[buffer(4)]], // [T, N_total]
    constant QLinearParams& p      [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    const uint tid = tid2.x;
    const uint n0 = tgp.x * 64u;
    const uint t0 = tgp.y * 64u;
    if (n0 >= p.row_count || t0 >= p.T) return;

    threadgroup half Ws[64 * 64]; // [BN=64, BK=64] row-major (transposed by matmul2d!)

    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(x, dextents<int32_t, 2>(int(p.K), int(p.T)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(Ws, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto acc = op.get_destination_cooperative_tensor<decltype(A.slice(0, int(t0))), decltype(B), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint n_groups = p.K >> 6;
    const uint my_r = tid >> 2;       // 0..31 (loads row my_r and row my_r + 32!)
    const uint my_q = tid & 3u;       // 0..3  (2 uint32s = 16 4-bit weights per thread)
    const bool rv0 = (n0 + my_r) < p.row_count;
    const bool rv1 = (n0 + 32u + my_r) < p.row_count;
    const uint wr0 = p.row_start + n0 + (rv0 ? my_r : 0u);
    const uint wr1 = p.row_start + n0 + (rv1 ? (32u + my_r) : 0u);

    const device uint2* wp0 = reinterpret_cast<const device uint2*>(weight + size_t(wr0) * p.wpr);
    const device half*  sp0 = scales + size_t(wr0) * p.gpr;
    const device half*  bp0 = biases + size_t(wr0) * p.gpr;
    const device uint2* wp1 = reinterpret_cast<const device uint2*>(weight + size_t(wr1) * p.wpr);
    const device half*  sp1 = scales + size_t(wr1) * p.gpr;
    const device half*  bp1 = biases + size_t(wr1) * p.gpr;

    for (uint grp = 0u; grp < n_groups; ++grp) {
        threadgroup half* wd0 = Ws + my_r * 64u + my_q * 16u;
        if (rv0) {
            const half sc = sp0[grp], bi = bp0[grp];
            const uint2 pk = wp0[grp * 4u + my_q];
            uint w0 = pk.x, w1 = pk.y;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                wd0[j]      = fma(sc, half((w0 >> (j * 4u)) & 15u), bi);
                wd0[8u + j] = fma(sc, half((w1 >> (j * 4u)) & 15u), bi);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) wd0[j] = 0.0h;
        }

        threadgroup half* wd1 = Ws + (32u + my_r) * 64u + my_q * 16u;
        if (rv1) {
            const half sc = sp1[grp], bi = bp1[grp];
            const uint2 pk = wp1[grp * 4u + my_q];
            uint w0 = pk.x, w1 = pk.y;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                wd1[j]      = fma(sc, half((w0 >> (j * 4u)) & 15u), bi);
                wd1[8u + j] = fma(sc, half((w1 >> (j * 4u)) & 15u), bi);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) wd1[j] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = A.slice(int(grp * 64u), int(t0));
        op.run(mA, B, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto coord = acc.get_multidimensional_index(i); // coord[0]=col (n), coord[1]=row (t)
            const uint lr = n0 + uint(coord[0]);
            const uint lt = t0 + uint(coord[1]);
            if (lt < p.T && lr < p.row_count) {
                out[size_t(lt) * p.N_total + p.out_col_offset + lr] = half(acc[i]);
            }
        }
    }
}

// 6h. Apple M5 Metal 4 Hardware Neural Accelerator 4-bit Prefill for Looped Sliding in_proj!
// Every 64-row tile belongs cleanly to one stream (3072, 4096, 5120 are exact multiples of 64!).
kernel void inkling2_q4_mpp_looped_inproj(
    device half*            xqkv   [[buffer(0)]], // [3, T, H]
    const device uint*      weight [[buffer(1)]],
    const device half*      scales [[buffer(2)]],
    const device half*      biases [[buffer(3)]],
    device half*            out    [[buffer(4)]], // [T, 8600]
    constant QLinearParams& p      [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    const uint tid = tid2.x;
    const uint n0 = tgp.x * 64u;
    const uint t0 = tgp.y * 64u;
    if (n0 >= p.row_count || t0 >= p.T) return;

    const uint stream = (n0 < 3072u || n0 >= 5120u) ? 0u : ((n0 < 4096u) ? 1u : 2u);
    device half* x_stream = xqkv + size_t(stream) * p.T * p.K;

    threadgroup half Ws[64 * 64];
    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(x_stream, dextents<int32_t, 2>(int(p.K), int(p.T)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(Ws, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto acc = op.get_destination_cooperative_tensor<decltype(A.slice(0, int(t0))), decltype(B), float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint n_groups = p.K >> 6;
    const uint my_r = tid >> 2;
    const uint my_q = tid & 3u;
    const bool rv0 = (n0 + my_r) < p.row_count;
    const bool rv1 = (n0 + 32u + my_r) < p.row_count;
    const uint wr0 = n0 + (rv0 ? my_r : 0u);
    const uint wr1 = n0 + (rv1 ? (32u + my_r) : 0u);

    const device uint2* wp0 = reinterpret_cast<const device uint2*>(weight + size_t(wr0) * p.wpr);
    const device half*  sp0 = scales + size_t(wr0) * p.gpr;
    const device half*  bp0 = biases + size_t(wr0) * p.gpr;
    const device uint2* wp1 = reinterpret_cast<const device uint2*>(weight + size_t(wr1) * p.wpr);
    const device half*  sp1 = scales + size_t(wr1) * p.gpr;
    const device half*  bp1 = biases + size_t(wr1) * p.gpr;

    for (uint grp = 0u; grp < n_groups; ++grp) {
        threadgroup half* wd0 = Ws + my_r * 64u + my_q * 16u;
        if (rv0) {
            const half sc = sp0[grp], bi = bp0[grp];
            const uint2 pk = wp0[grp * 4u + my_q];
            uint w0 = pk.x, w1 = pk.y;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                wd0[j]      = fma(sc, half((w0 >> (j * 4u)) & 15u), bi);
                wd0[8u + j] = fma(sc, half((w1 >> (j * 4u)) & 15u), bi);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) wd0[j] = 0.0h;
        }

        threadgroup half* wd1 = Ws + (32u + my_r) * 64u + my_q * 16u;
        if (rv1) {
            const half sc = sp1[grp], bi = bp1[grp];
            const uint2 pk = wp1[grp * 4u + my_q];
            uint w0 = pk.x, w1 = pk.y;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                wd1[j]      = fma(sc, half((w0 >> (j * 4u)) & 15u), bi);
                wd1[8u + j] = fma(sc, half((w1 >> (j * 4u)) & 15u), bi);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) wd1[j] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = A.slice(int(grp * 64u), int(t0));
        op.run(mA, B, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto coord = acc.get_multidimensional_index(i);
            const uint lr = n0 + uint(coord[0]);
            const uint lt = t0 + uint(coord[1]);
            if (lt < p.T && lr < p.row_count) {
                out[size_t(lt) * p.N_total + lr] = half(acc[i]);
            }
        }
    }
}
#endif

// 6f. GPU-Driven Multi-Step Token Commit (enables K=4..8 decode steps in ONE MTLCommandBuffer!)
kernel void inkling2_step_commit_token(
    const device int* argmax_in [[buffer(0)]],
    device int*       tok_slot  [[buffer(1)]],
    device int*       out_ring  [[buffer(2)]],
    constant uint&    step_idx  [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        int tok = argmax_in[0];
        tok_slot[0] = tok;
        out_ring[step_idx] = tok;
    }
}

// ----------------------------------------------------------------------------
// 7. Short Conv (Static) + Dynamic Conv (Full-Attn K/V)
// Updates conv_state in-place (3 rows [0..2], oldest at 0, newest at 2).
// Grid: (ceil(C / 256), 1, 1) of 256 threads — processes all T tokens sequentially
// in registers for channel c! Zero extra padded buffer allocation!
// ----------------------------------------------------------------------------
struct ShortConvParams {
    uint T;
    uint C;
    uint in_stride;     // row stride of x_in (e.g. 8600 for in_proj or 2304 for o_proj)
    uint in_col_offset; // column offset in x_in (e.g. 3072 for k, 4096 for v)
    uint has_residual;  // 0 or 1
    uint out_is_f32;    // 1 = write float to out_f32, 0 = write half to out_half
    uint res_is_f32;    // 1 = residual is float, 0 = residual is half
    uint save_hist;     // 1 = write xp[0..2+T] into hist_out for exact verify rollback
    float scale;        // 1 / sqrt(5)
};

kernel void inkling2_short_conv(
    const device half*  x_in     [[buffer(0)]],
    const device float* conv_w   [[buffer(1)]], // [C, 4]
    device float*       state    [[buffer(2)]], // [3, C]
    const device void*  residual [[buffer(3)]], // [T, C]
    device half*        out_half [[buffer(4)]],
    device float*       out_f32  [[buffer(5)]],
    device float*       hist_out [[buffer(6)]], // [3 + T, C] if save_hist
    constant ShortConvParams& p  [[buffer(7)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.C) return;
    float s0 = state[0u * p.C + c];
    float s1 = state[1u * p.C + c];
    float s2 = state[2u * p.C + c];
    if (p.save_hist) {
        hist_out[0u * p.C + c] = s0;
        hist_out[1u * p.C + c] = s1;
        hist_out[2u * p.C + c] = s2;
    }
    const float w0 = conv_w[size_t(c) * 4u + 0u];
    const float w1 = conv_w[size_t(c) * 4u + 1u];
    const float w2 = conv_w[size_t(c) * 4u + 2u];
    const float w3 = conv_w[size_t(c) * 4u + 3u];

    for (uint t = 0u; t < p.T; ++t) {
        float x = float(x_in[size_t(t) * p.in_stride + p.in_col_offset + c]);
        if (p.save_hist) hist_out[size_t(3u + t) * p.C + c] = x;
        float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        float o = float(half((conv + x) * p.scale));
        if (p.has_residual) {
            float r = p.res_is_f32
                ? reinterpret_cast<const device float*>(residual)[size_t(t) * p.C + c]
                : float(reinterpret_cast<const device half*>(residual)[size_t(t) * p.C + c]);
            o = r + o;
        }
        if (p.out_is_f32) out_f32[size_t(t) * p.C + c] = o;
        else              out_half[size_t(t) * p.C + c] = half(o);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    state[0u * p.C + c] = s0;
    state[1u * p.C + c] = s1;
    state[2u * p.C + c] = s2;
}

struct DynConvParams {
    uint T;
    uint C;             // 1024
    uint in_stride;     // 1056 (= 1024 + 32)
    uint n_kv;          // 8
    uint out_is_f32;    // 0 for k (half), 1 for v (fp32)
    uint save_hist;     // 1 = record xp[0..2+T] for exact verify rollback
    float scale;        // 1 / 3.0f
};

kernel void inkling2_dynamic_conv(
    const device half*  kv_proj  [[buffer(0)]], // [T, 1056]: [0..1023] = x, [1024..1055] = dyn [8, 4]
    const device float* static_w [[buffer(1)]], // [4, 1024] lag 0 = current
    device float*       state    [[buffer(2)]], // [3, 1024]
    device half*        out_half [[buffer(3)]],
    device float*       out_f32  [[buffer(4)]],
    device float*       hist_out [[buffer(5)]], // [3 + T, 1024]
    constant DynConvParams& p    [[buffer(6)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.C) return;
    const uint head = c / (p.C / p.n_kv);
    float s0 = state[0u * p.C + c]; // t-3 (lag 3)
    float s1 = state[1u * p.C + c]; // t-2 (lag 2)
    float s2 = state[2u * p.C + c]; // t-1 (lag 1)
    if (p.save_hist) {
        hist_out[0u * p.C + c] = s0;
        hist_out[1u * p.C + c] = s1;
        hist_out[2u * p.C + c] = s2;
    }
    const float sw0 = static_w[0u * p.C + c];
    const float sw1 = static_w[1u * p.C + c];
    const float sw2 = static_w[2u * p.C + c];
    const float sw3 = static_w[3u * p.C + c];

    for (uint t = 0u; t < p.T; ++t) {
        const device half* row = kv_proj + size_t(t) * p.in_stride;
        float x = float(row[c]);
        if (p.save_hist) hist_out[size_t(3u + t) * p.C + c] = x;
        const device half* drow = row + p.C + head * 4u;
        float acc = x  * (sw0 + float(drow[0]))
                  + s2 * (sw1 + float(drow[1]))
                  + s1 * (sw2 + float(drow[2]))
                  + s0 * (sw3 + float(drow[3]));
        float o = float(half((acc + x) * p.scale));
        if (p.out_is_f32) out_f32[size_t(t) * p.C + c] = o;
        else              out_half[size_t(t) * p.C + c] = half(o);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    state[0u * p.C + c] = s0;
    state[1u * p.C + c] = s1;
    state[2u * p.C + c] = s2;
}

// ----------------------------------------------------------------------------
// 8. Fused QKV Post (L2 Clip on Q/K/R, Unit-RMS on V, Log-Tau on Q/R, KV Store!)
// Supports FP16 (kv_format=0), INT8 per-head (kv_format=1, 132B/head),
// and NVFP4-E2M1 per-16-group (kv_format=2, 80B/head -> 64K ctx in < 1 GiB!)
// ----------------------------------------------------------------------------
constant float kKvE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline uchar quantize_e2m1_scalar(float v) {
    uchar sign = (v < 0.0f) ? 8u : 0u;
    float a = fabs(v);
    uchar mag;
    if      (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else                mag = 7u;
    return sign | mag;
}

inline void store_kv_head_quant(
    device uchar* dst_base,
    uint slot, uint hk, uint kv_format,
    float x0, float x1, float x2, float x3,
    uint lane
) {
    const size_t head_idx = size_t(slot) * 8u + hk;
    if (kv_format == 0u) {
        // FP16 (256 B/head)
        device half* dst = reinterpret_cast<device half*>(dst_base + head_idx * 256u);
        dst[lane * 4u + 0u] = half(x0); dst[lane * 4u + 1u] = half(x1);
        dst[lane * 4u + 2u] = half(x2); dst[lane * 4u + 3u] = half(x3);
    } else if (kv_format == 1u) {
        // INT8 per-head symmetric (132 B/head: 128 int8 + 4B float scale)
        float amax = simd_max(max(max(fabs(x0), fabs(x1)), max(fabs(x2), fabs(x3))));
        float sc = max(amax, 1e-8f) / 127.0f;
        float inv_sc = 127.0f / max(amax, 1e-8f);
        device uchar* row = dst_base + head_idx * 132u;
        device char4* q4 = reinterpret_cast<device char4*>(row);
        q4[lane] = char4(
            char(clamp(rint(x0 * inv_sc), -127.0f, 127.0f)),
            char(clamp(rint(x1 * inv_sc), -127.0f, 127.0f)),
            char(clamp(rint(x2 * inv_sc), -127.0f, 127.0f)),
            char(clamp(rint(x3 * inv_sc), -127.0f, 127.0f))
        );
        if (lane == 0u) {
            *reinterpret_cast<device float*>(row + 128u) = sc;
        }
    } else {
        // NVFP4-E2M1 per-16-element group (80 B/head: 64B packed nibbles + 8 half scales)
        float local_max = max(max(fabs(x0), fabs(x1)), max(fabs(x2), fabs(x3)));
        // 4 consecutive lanes = 16 elements!
        local_max = max(local_max, simd_shuffle_xor(local_max, 1));
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        float sc = max(local_max, 1e-8f) / 6.0f;
        float inv_sc = 6.0f / max(local_max, 1e-8f);
        uchar n0 = quantize_e2m1_scalar(x0 * inv_sc);
        uchar n1 = quantize_e2m1_scalar(x1 * inv_sc);
        uchar n2 = quantize_e2m1_scalar(x2 * inv_sc);
        uchar n3 = quantize_e2m1_scalar(x3 * inv_sc);
        device uchar* row = dst_base + head_idx * 80u;
        row[lane * 2u + 0u] = n0 | (n1 << 4);
        row[lane * 2u + 1u] = n2 | (n3 << 4);
        if ((lane & 3u) == 0u) {
            reinterpret_cast<device half*>(row + 64u)[lane >> 2] = half(sc);
        }
    }
}

inline float4 load_kv_head_quant(
    const device uchar* base,
    uint slot, uint hk, uint kv_format,
    uint lane
) {
    const size_t head_idx = size_t(slot) * 8u + hk;
    if (kv_format == 0u) {
        const device half4* p4 = reinterpret_cast<const device half4*>(base + head_idx * 256u);
        return float4(p4[lane]);
    } else if (kv_format == 1u) {
        const device uchar* row = base + head_idx * 132u;
        const char4 q = reinterpret_cast<const device char4*>(row)[lane];
        const float sc = *reinterpret_cast<const device float*>(row + 128u);
        return float4(q) * sc;
    } else {
        const device uchar* row = base + head_idx * 80u;
        const uchar b0 = row[lane * 2u + 0u];
        const uchar b1 = row[lane * 2u + 1u];
        const float sc = float(reinterpret_cast<const device half*>(row + 64u)[lane >> 2]);
        return float4(
            kKvE2M1Lut[b0 & 15u],
            kKvE2M1Lut[b0 >> 4],
            kKvE2M1Lut[b1 & 15u],
            kKvE2M1Lut[b1 >> 4]
        ) * sc;
    }
}

struct QkvPostStoreParams {
    uint T;
    uint pos_start;     // absolute position of token 0 in this step
    uint in_stride;     // stride of q_proj / in_proj output (8600 sliding, 6552 full)
    uint r_col_offset;  // 5120 sliding, 3072 full
    uint kv_capacity;   // 1024 for sliding ring, max_seq for full
    uint is_sliding;    // 1 = ring (pos & (cap-1)), 0 = linear (pos)
    uint kv_format;     // 0 = FP16, 1 = INT8, 2 = NVFP4-E2M1
    float qk_clip;      // 22.627417
    float r_clip;       // 8.0
    float log_floor;    // 8192.0
    float log_alpha;    // 0.1
};

kernel void inkling2_qkv_post_store(
    const device half*  q_proj_out [[buffer(0)]], // [T, in_stride]: q at col 0, r at r_col_offset
    const device half*  k_conv_out [[buffer(1)]], // [T, 1024]
    const device float* v_conv_out [[buffer(2)]], // [T, 1024]
    const device float* q_scale    [[buffer(3)]], // [24, 128]
    const device float* r_scale    [[buffer(4)]], // [24, 16]
    device half*        q_out      [[buffer(5)]], // [T, 24, 128]
    device half*        r_out      [[buffer(6)]], // [T, 24, 16]
    device uchar*       k_cache    [[buffer(7)]], // [cap, 8, row_bytes(kv_format)]
    device uchar*       v_cache    [[buffer(8)]], // [cap, 8, row_bytes(kv_format)]
    constant QkvPostStoreParams& p [[buffer(9)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint task = tgp.x;
    const uint t = tgp.y;
    if (t >= p.T) return;

    const uint pos = p.pos_start + t;
    float tau = 1.0f;
    if (!p.is_sliding) {
        float ratio = max(float(pos + 1u) / p.log_floor, 1.0f);
        tau = 1.0f + p.log_alpha * metal::log(ratio);
    }

    if (task < 24u) {
        const uint h = task;
        const device half*  qp = q_proj_out + size_t(t) * p.in_stride + h * 128u;
        const device float* sp = q_scale + h * 128u;
        float x0 = float(qp[lane * 4u + 0u]) * sp[lane * 4u + 0u];
        float x1 = float(qp[lane * 4u + 1u]) * sp[lane * 4u + 1u];
        float x2 = float(qp[lane * 4u + 2u]) * sp[lane * 4u + 2u];
        float x3 = float(qp[lane * 4u + 3u]) * sp[lane * 4u + 3u];
        float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
        float f = min(p.qk_clip / (metal::precise::sqrt(sq) + 1e-6f), 1.0f);
        device half* dst = q_out + (size_t(t) * 24u + h) * 128u;
        half o0 = half(x0 * f), o1 = half(x1 * f), o2 = half(x2 * f), o3 = half(x3 * f);
        if (!p.is_sliding) {
            o0 = half(float(o0) * tau); o1 = half(float(o1) * tau);
            o2 = half(float(o2) * tau); o3 = half(float(o3) * tau);
        }
        dst[lane * 4u + 0u] = o0; dst[lane * 4u + 1u] = o1;
        dst[lane * 4u + 2u] = o2; dst[lane * 4u + 3u] = o3;
    } else if (task < 32u) {
        const uint hk = task - 24u;
        const device half* kp = k_conv_out + size_t(t) * 1024u + hk * 128u;
        float x0 = float(kp[lane * 4u + 0u]);
        float x1 = float(kp[lane * 4u + 1u]);
        float x2 = float(kp[lane * 4u + 2u]);
        float x3 = float(kp[lane * 4u + 3u]);
        float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
        float f = min(p.qk_clip / (metal::precise::sqrt(sq) + 1e-6f), 1.0f);
        const uint slot = p.is_sliding ? (pos & (p.kv_capacity - 1u)) : pos;
        store_kv_head_quant(k_cache, slot, hk, p.kv_format, x0 * f, x1 * f, x2 * f, x3 * f, lane);
    } else if (task < 40u) {
        const uint hk = task - 32u;
        const device float* vp = v_conv_out + size_t(t) * 1024u + hk * 128u;
        float x0 = vp[lane * 4u + 0u];
        float x1 = vp[lane * 4u + 1u];
        float x2 = vp[lane * 4u + 2u];
        float x3 = vp[lane * 4u + 3u];
        float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
        float inv = metal::precise::rsqrt(sq / 128.0f + 1e-6f);
        const uint slot = p.is_sliding ? (pos & (p.kv_capacity - 1u)) : pos;
        store_kv_head_quant(v_cache, slot, hk, p.kv_format, x0 * inv, x1 * inv, x2 * inv, x3 * inv, lane);
    } else {
        const uint h = task - 40u;
        const device half*  rp = q_proj_out + size_t(t) * p.in_stride + p.r_col_offset + h * 16u;
        const device float* sp = r_scale + h * 16u;
        float xv = (lane < 16u) ? (float(rp[lane]) * sp[lane]) : 0.0f;
        float sq = simd_sum(xv * xv);
        float f = min(p.r_clip / (metal::precise::sqrt(sq) + 1e-6f), 1.0f);
        if (lane < 16u) {
            half o = half(xv * f);
            if (!p.is_sliding) o = half(float(o) * tau);
            r_out[(size_t(t) * 24u + h) * 16u + lane] = o;
        }
    }
}

// ----------------------------------------------------------------------------
// 9. Relative Bias Projection: rel[t, h, dist] = dot(r[t, h, 0..15], rel_proj[0..15, dist])
// Only computes dist in [0 .. max_dist-1] where max_dist = min(1024, pos_end)!
// Grid: (ceil(max_dist / 32), 24, T), Threadgroup: (32, 1, 1)
// ----------------------------------------------------------------------------
struct RelProjParams {
    uint T;
    uint max_dist; // <= 1024
    uint rel_extent; // 1024
};

kernel void inkling2_rel_proj(
    const device half* r_in     [[buffer(0)]], // [T, 24, 16]
    const device half* rel_proj [[buffer(1)]], // [16, 1024]
    device half*       rel_out  [[buffer(2)]], // [T, 24, 1024]
    constant RelProjParams& p   [[buffer(3)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint d_idx = tgp.x * 32u + lane;
    const uint h = tgp.y;
    const uint t = tgp.z;
    if (d_idx >= p.max_dist || t >= p.T) return;

    const device half* rp = r_in + (size_t(t) * 24u + h) * 16u;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        acc = fma(float(rp[k]), float(rel_proj[size_t(k) * p.rel_extent + d_idx]), acc);
    }
    rel_out[(size_t(t) * 24u + h) * p.rel_extent + d_idx] = half(acc);
}

// ----------------------------------------------------------------------------
// 10. Fused Inkling-2-Mini Split-K Flash-Decode Attention + Sink + Output Gate!
// Handles BOTH sliding ring (window=1024) AND full attention (linear KV)!
// Single-stage for seq <= 512 (zero partial write!), 2-stage split-K for longer ctx!
// Grid (single-stage): (24, T, 1) threadgroups of 128 threads (4 SGs cooperating over keys!)
//   Actually: 1 threadgroup (128 threads = 4 SGs) per (head h, token t):
//   Each SG processes 1/4 of the keys in parallel with half4 vectorized Q*K & P*V
//   (4 elements of D=128 per lane!), then 4 SGs merge their online softmax (m, l, o)
//   in threadgroup memory + fold in the learned `sink` + multiply by `sigmoid(gate)`!
//   That gives 24 * 128 = 3,072 active threads even at T=1 AND ZERO intermediate buffers!
// ----------------------------------------------------------------------------
struct AttnDecodeParams {
    uint T;
    uint pos_start;
    uint kv_capacity;
    uint is_sliding;
    uint kv_format;       // 0 = FP16, 1 = INT8, 2 = NVFP4-E2M1
    uint window;          // 1024 if sliding, 0 if full
    uint rel_extent;      // 1024
    uint in_stride;       // stride of in_proj / q_proj (for reading gate & sink directly!)
    uint gate_col_offset; // 5504 sliding, 3456 full
    uint sink_col_offset; // 8576 sliding, 6528 full
    float scale;          // 1 / sqrt(128)
};

kernel void inkling2_attn_decode_gated(
    const device half*  q_in       [[buffer(0)]], // [T, 24, 128]
    const device uchar* k_cache    [[buffer(1)]], // [cap, 8, row_bytes(kv_format)]
    const device uchar* v_cache    [[buffer(2)]], // [cap, 8, row_bytes(kv_format)]
    const device half*  rel_in     [[buffer(3)]], // [T, 24, 1024]
    const device half*  q_proj_out [[buffer(4)]], // [T, in_stride] -> gate & sink
    device half*        out_gated  [[buffer(5)]], // [T, 3072]
    constant AttnDecodeParams& p   [[buffer(6)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= 24u || t >= p.T) return;

    const uint hk = h / 3u; // GQA 24 / 8 = 3
    const int pos = int(p.pos_start + t);
    const int k_lo = (p.window > 0u) ? max(0, pos - int(p.window) + 1) : 0;
    const int k_hi = pos; // inclusive

    // Load Q[t, h, 4*lane .. 4*lane+3] into registers once!
    const device half4* q4 = reinterpret_cast<const device half4*>(q_in + (size_t(t) * 24u + h) * 128u);
    const float4 qv = float4(q4[lane]) * p.scale;
    const device half* relp = rel_in + (size_t(t) * 24u + h) * p.rel_extent;

    float m = -INFINITY;
    float l = 0.0f;
    float4 o = float4(0.0f);

    const uint cap_mask = p.kv_capacity - 1u;
    for (int kp = k_lo + int(sg); kp <= k_hi; kp += 4) {
        const uint slot = p.is_sliding ? (uint(kp) & cap_mask) : uint(kp);
        float4 kv = load_kv_head_quant(k_cache, slot, hk, p.kv_format, lane);
        float dot_part = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)));
        float score = simd_sum(dot_part);
        const int dist = pos - kp;
        if (dist < int(p.rel_extent)) {
            score += float(relp[dist]);
        }

        float m_new = max(m, score);
        float alpha = (l > 0.0f) ? metal::exp(m - m_new) : 0.0f;
        float beta  = metal::exp(score - m_new);
        float4 vv = load_kv_head_quant(v_cache, slot, hk, p.kv_format, lane);
        o = o * alpha + vv * beta;
        l = l * alpha + beta;
        m = m_new;
    }

    // Merge 4 simdgroups + virtual sink in threadgroup memory
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_o[4][32];

    if (lane == 0u) {
        sm_m[sg] = m;
        sm_l[sg] = l;
    }
    sm_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float sink_val = float(q_proj_out[size_t(t) * p.in_stride + p.sink_col_offset + h]);
        float fm = sink_val;
        float fl = 1.0f;
        float4 fo = float4(0.0f);

        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            float sl = sm_l[s];
            if (sl > 0.0f) {
                float sm = sm_m[s];
                float m_new = max(fm, sm);
                float a0 = metal::exp(fm - m_new);
                float a1 = metal::exp(sm - m_new);
                fo = fo * a0 + sm_o[s][lane] * a1;
                fl = fl * a0 + sl * a1;
                fm = m_new;
            }
        }
        float inv_l = 1.0f / fl;
        fo *= inv_l;

        // Fused sigmoid output gate!
        const device half4* g4 = reinterpret_cast<const device half4*>(
            q_proj_out + size_t(t) * p.in_stride + p.gate_col_offset + h * 128u);
        float4 gv = float4(g4[lane]);
        float4 gated = float4(
            fo.x * fast_sigmoid(gv.x),
            fo.y * fast_sigmoid(gv.y),
            fo.z * fast_sigmoid(gv.z),
            fo.w * fast_sigmoid(gv.w)
        );
        device half4* dst = reinterpret_cast<device half4*>(out_gated + size_t(t) * 3072u + h * 128u);
        dst[lane] = half4(gated);
    }
}

// ----------------------------------------------------------------------------
// 11. Parallel Router GEMV (32 TGs = all 10 M5 cores!) + 1-SG Top-8 Select
// 11a. Grid: (32, T, 1), TG: (128, 1, 1) -> 4 experts per TG x 32 TGs = 128 experts!
// ----------------------------------------------------------------------------
struct RouterParams {
    uint T;
    uint H;         // 2304
    uint E;         // 128
    uint K;         // 8
    float route_scale; // 8.0
};

kernel void inkling2_router_gemv(
    const device float* x_f32     [[buffer(0)]], // [T, 2304]
    const device float* r_weight  [[buffer(1)]], // [128, 2304]
    device float*       logits_out [[buffer(2)]], // [T, 128]
    constant RouterParams& p      [[buffer(3)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint e = tgp.x * 4u + sg;
    const uint t = tgp.y;
    if (e >= p.E || t >= p.T) return;
    const device float4* x4 = reinterpret_cast<const device float4*>(x_f32 + size_t(t) * p.H);
    const device float4* w4 = reinterpret_cast<const device float4*>(r_weight + size_t(e) * p.H);
    const uint VECS = p.H >> 2; // 576 (= 32 * 18, exact!)
    float acc = 0.0f;
    for (uint v = lane; v < VECS; v += 32u) {
        float4 xv = x4[v];
        float4 wv = w4[v];
        acc = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc))));
    }
    float logit = simd_sum(acc);
    if (lane == 0u) logits_out[size_t(t) * p.E + e] = logit;
}

// 11b. Grid: (T, 1, 1), TG: (32, 1, 1) -> Sigmoid + Bias Top-8 + Renorm * 8.0 (~1 us!)
kernel void inkling2_router_select(
    const device float* logits_in [[buffer(0)]], // [T, 128]
    const device float* r_bias    [[buffer(1)]], // [128]
    device uint*        inds_out  [[buffer(2)]], // [T, 8]
    device float*       w_out     [[buffer(3)]], // [T, 8]
    constant RouterParams& p      [[buffer(4)]],
    uint t    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    const device float* lg = logits_in + size_t(t) * 128u;
    float s0 = fast_sigmoid(lg[lane + 0u]);
    float s1 = fast_sigmoid(lg[lane + 32u]);
    float s2 = fast_sigmoid(lg[lane + 64u]);
    float s3 = fast_sigmoid(lg[lane + 96u]);
    float k0 = s0 + r_bias[lane + 0u];
    float k1 = s1 + r_bias[lane + 32u];
    float k2 = s2 + r_bias[lane + 64u];
    float k3 = s3 + r_bias[lane + 96u];

    uint  chosen0 = 0, chosen1 = 0, chosen2 = 0, chosen3 = 0;
    uint  chosen4 = 0, chosen5 = 0, chosen6 = 0, chosen7 = 0;
    float picked0 = 0, picked1 = 0, picked2 = 0, picked3 = 0;
    float picked4 = 0, picked5 = 0, picked6 = 0, picked7 = 0;
    float total = 0.0f;

    #define PICK_NEXT(CH, PK) { \
        float best = k0; uint bidx = lane; \
        if (k1 > best) { best = k1; bidx = lane + 32u; } \
        if (k2 > best) { best = k2; bidx = lane + 64u; } \
        if (k3 > best) { best = k3; bidx = lane + 96u; } \
        float top = simd_max(best); \
        uint mine = (best == top) ? bidx : 0xFFFFFFFFu; \
        uint win = simd_min(mine); \
        float sw = 0.0f; \
        if (win == lane)          { sw = s0; k0 = -INFINITY; } \
        else if (win == lane+32u) { sw = s1; k1 = -INFINITY; } \
        else if (win == lane+64u) { sw = s2; k2 = -INFINITY; } \
        else if (win == lane+96u) { sw = s3; k3 = -INFINITY; } \
        sw = simd_sum(sw); \
        CH = win; PK = sw; total += sw; \
    }
    PICK_NEXT(chosen0, picked0);
    PICK_NEXT(chosen1, picked1);
    PICK_NEXT(chosen2, picked2);
    PICK_NEXT(chosen3, picked3);
    PICK_NEXT(chosen4, picked4);
    PICK_NEXT(chosen5, picked5);
    PICK_NEXT(chosen6, picked6);
    PICK_NEXT(chosen7, picked7);
    #undef PICK_NEXT

    if (lane == 0u) {
        float norm = p.route_scale / (total + 1e-20f);
        device uint*  idst = inds_out + size_t(t) * 8u;
        device float* wdst = w_out    + size_t(t) * 8u;
        idst[0] = chosen0; wdst[0] = picked0 * norm;
        idst[1] = chosen1; wdst[1] = picked1 * norm;
        idst[2] = chosen2; wdst[2] = picked2 * norm;
        idst[3] = chosen3; wdst[3] = picked3 * norm;
        idst[4] = chosen4; wdst[4] = picked4 * norm;
        idst[5] = chosen5; wdst[5] = picked5 * norm;
        idst[6] = chosen6; wdst[6] = picked6 * norm;
        idst[7] = chosen7; wdst[7] = picked7 * norm;
    }
}

// ----------------------------------------------------------------------------
// 12. Pure Metal v4 Zero-Spill Half4 3-bit MoE Kernels (90.8 GB/s verified!)
//     + Fused W2 + Weighted Sum + MLP Short-Conv + Residual Add for T=1!
//     + Expert-grouped T=2..16 verify/prefill kernels!
// ----------------------------------------------------------------------------
#define UNPACK3_0(a,b,d) half4(half((a       )&7u), half((a>> 3u)&7u), half((a>> 6u)&7u), half((a>> 9u)&7u))
#define UNPACK3_1(a,b,d) half4(half((a>>12u)&7u), half((a>>15u)&7u), half((a>>18u)&7u), half((a>>21u)&7u))
#define UNPACK3_2(a,b,d) half4(half((a>>24u)&7u), half((a>>27u)&7u), half(((a>>30u)|(b<<2u))&7u), half((b>>1u)&7u))
#define UNPACK3_3(a,b,d) half4(half((b>> 4u)&7u), half((b>> 7u)&7u), half((b>>10u)&7u), half((b>>13u)&7u))
#define UNPACK3_4(a,b,d) half4(half((b>>16u)&7u), half((b>>19u)&7u), half((b>>22u)&7u), half((b>>25u)&7u))
#define UNPACK3_5(a,b,d) half4(half((b>>28u)&7u), half(((b>>31u)|(d<<1u))&7u), half((d>>2u)&7u), half((d>>5u)&7u))
#define UNPACK3_6(a,b,d) half4(half((d>> 8u)&7u), half((d>>11u)&7u), half((d>>14u)&7u), half((d>>17u)&7u))
#define UNPACK3_7(a,b,d) half4(half((d>>20u)&7u), half((d>>23u)&7u), half((d>>26u)&7u), half((d>>29u)&7u))

inline void dot32_e3_dual_1(
    uint ga, uint gb, uint gd, uint ua, uint ub, uint ud,
    const device half4* xp0,
    thread float& dg0, thread float& du0, thread float& xs0
) {
    half4 ag0 = 0.0h, au0 = 0.0h, sx0 = 0.0h;
    #define S3D1(idx) { \
        half4 wg = UNPACK3_##idx(ga,gb,gd); \
        half4 wu = UNPACK3_##idx(ua,ub,ud); \
        half4 v0 = xp0[idx]; sx0 += v0; ag0 = fma(v0, wg, ag0); au0 = fma(v0, wu, au0); \
    }
    S3D1(0); S3D1(1); S3D1(2); S3D1(3); S3D1(4); S3D1(5); S3D1(6); S3D1(7);
    #undef S3D1
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
}

inline void dot32_e3_dual_2(
    uint ga, uint gb, uint gd, uint ua, uint ub, uint ud,
    const device half4* xp0, const device half4* xp1,
    thread float& dg0, thread float& du0, thread float& xs0,
    thread float& dg1, thread float& du1, thread float& xs1
) {
    half4 ag0 = 0.0h, au0 = 0.0h, sx0 = 0.0h;
    half4 ag1 = 0.0h, au1 = 0.0h, sx1 = 0.0h;
    #define S3D2(idx) { \
        half4 wg = UNPACK3_##idx(ga,gb,gd); \
        half4 wu = UNPACK3_##idx(ua,ub,ud); \
        half4 v0 = xp0[idx]; sx0 += v0; ag0 = fma(v0, wg, ag0); au0 = fma(v0, wu, au0); \
        half4 v1 = xp1[idx]; sx1 += v1; ag1 = fma(v1, wg, ag1); au1 = fma(v1, wu, au1); \
    }
    S3D2(0); S3D2(1); S3D2(2); S3D2(3); S3D2(4); S3D2(5); S3D2(6); S3D2(7);
    #undef S3D2
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
    dg1 = h4sum(ag1); du1 = h4sum(au1); xs1 = h4sum(sx1);
}

inline void dot32_e3_dual_3(
    uint ga, uint gb, uint gd, uint ua, uint ub, uint ud,
    const device half4* xp0, const device half4* xp1, const device half4* xp2,
    thread float& dg0, thread float& du0, thread float& xs0,
    thread float& dg1, thread float& du1, thread float& xs1,
    thread float& dg2, thread float& du2, thread float& xs2
) {
    half4 ag0 = 0.0h, au0 = 0.0h, sx0 = 0.0h;
    half4 ag1 = 0.0h, au1 = 0.0h, sx1 = 0.0h;
    half4 ag2 = 0.0h, au2 = 0.0h, sx2 = 0.0h;
    #define S3D3(idx) { \
        half4 wg = UNPACK3_##idx(ga,gb,gd); \
        half4 wu = UNPACK3_##idx(ua,ub,ud); \
        half4 v0 = xp0[idx]; sx0 += v0; ag0 = fma(v0, wg, ag0); au0 = fma(v0, wu, au0); \
        half4 v1 = xp1[idx]; sx1 += v1; ag1 = fma(v1, wg, ag1); au1 = fma(v1, wu, au1); \
        half4 v2 = xp2[idx]; sx2 += v2; ag2 = fma(v2, wg, ag2); au2 = fma(v2, wu, au2); \
    }
    S3D3(0); S3D3(1); S3D3(2); S3D3(3); S3D3(4); S3D3(5); S3D3(6); S3D3(7);
    #undef S3D3
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
    dg1 = h4sum(ag1); du1 = h4sum(au1); xs1 = h4sum(sx1);
    dg2 = h4sum(ag2); du2 = h4sum(au2); xs2 = h4sum(sx2);
}

inline void dot32_e3_dual_4(
    uint ga, uint gb, uint gd, uint ua, uint ub, uint ud,
    const device half4* xp0, const device half4* xp1, const device half4* xp2, const device half4* xp3,
    thread float& dg0, thread float& du0, thread float& xs0,
    thread float& dg1, thread float& du1, thread float& xs1,
    thread float& dg2, thread float& du2, thread float& xs2,
    thread float& dg3, thread float& du3, thread float& xs3
) {
    half4 ag0 = 0.0h, au0 = 0.0h, sx0 = 0.0h;
    half4 ag1 = 0.0h, au1 = 0.0h, sx1 = 0.0h;
    half4 ag2 = 0.0h, au2 = 0.0h, sx2 = 0.0h;
    half4 ag3 = 0.0h, au3 = 0.0h, sx3 = 0.0h;
    #define S3D4(idx) { \
        half4 wg = UNPACK3_##idx(ga,gb,gd); \
        half4 wu = UNPACK3_##idx(ua,ub,ud); \
        half4 v0 = xp0[idx]; sx0 += v0; ag0 = fma(v0, wg, ag0); au0 = fma(v0, wu, au0); \
        half4 v1 = xp1[idx]; sx1 += v1; ag1 = fma(v1, wg, ag1); au1 = fma(v1, wu, au1); \
        half4 v2 = xp2[idx]; sx2 += v2; ag2 = fma(v2, wg, ag2); au2 = fma(v2, wu, au2); \
        half4 v3 = xp3[idx]; sx3 += v3; ag3 = fma(v3, wg, ag3); au3 = fma(v3, wu, au3); \
    }
    S3D4(0); S3D4(1); S3D4(2); S3D4(3); S3D4(4); S3D4(5); S3D4(6); S3D4(7);
    #undef S3D4
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
    dg1 = h4sum(ag1); du1 = h4sum(au1); xs1 = h4sum(sx1);
    dg2 = h4sum(ag2); du2 = h4sum(au2); xs2 = h4sum(sx2);
    dg3 = h4sum(ag3); du3 = h4sum(au3); xs3 = h4sum(sx3);
}

inline void dot32_e3_w2_1(uint a, uint b, uint d, const device half4* xp0, thread float& d0, thread float& xs0) {
    half4 a0 = 0.0h, s0 = 0.0h;
    #define W3S1(idx) { half4 w = UNPACK3_##idx(a,b,d); half4 v0 = xp0[idx]; s0 += v0; a0 = fma(v0, w, a0); }
    W3S1(0); W3S1(1); W3S1(2); W3S1(3); W3S1(4); W3S1(5); W3S1(6); W3S1(7);
    #undef W3S1
    d0 = h4sum(a0); xs0 = h4sum(s0);
}

inline void dot32_e3_w2_2(uint a, uint b, uint d, const device half4* xp0, const device half4* xp1,
                          thread float& d0, thread float& xs0, thread float& d1, thread float& xs1) {
    half4 a0 = 0.0h, s0 = 0.0h, a1 = 0.0h, s1 = 0.0h;
    #define W3S2(idx) { half4 w = UNPACK3_##idx(a,b,d); \
        half4 v0 = xp0[idx]; s0 += v0; a0 = fma(v0, w, a0); \
        half4 v1 = xp1[idx]; s1 += v1; a1 = fma(v1, w, a1); }
    W3S2(0); W3S2(1); W3S2(2); W3S2(3); W3S2(4); W3S2(5); W3S2(6); W3S2(7);
    #undef W3S2
    d0 = h4sum(a0); xs0 = h4sum(s0); d1 = h4sum(a1); xs1 = h4sum(s1);
}

inline void dot32_e3_w2_3(uint a, uint b, uint d, const device half4* xp0, const device half4* xp1, const device half4* xp2,
                          thread float& d0, thread float& xs0, thread float& d1, thread float& xs1, thread float& d2, thread float& xs2) {
    half4 a0 = 0.0h, s0 = 0.0h, a1 = 0.0h, s1 = 0.0h, a2 = 0.0h, s2 = 0.0h;
    #define W3S3(idx) { half4 w = UNPACK3_##idx(a,b,d); \
        half4 v0 = xp0[idx]; s0 += v0; a0 = fma(v0, w, a0); \
        half4 v1 = xp1[idx]; s1 += v1; a1 = fma(v1, w, a1); \
        half4 v2 = xp2[idx]; s2 += v2; a2 = fma(v2, w, a2); }
    W3S3(0); W3S3(1); W3S3(2); W3S3(3); W3S3(4); W3S3(5); W3S3(6); W3S3(7);
    #undef W3S3
    d0 = h4sum(a0); xs0 = h4sum(s0); d1 = h4sum(a1); xs1 = h4sum(s1); d2 = h4sum(a2); xs2 = h4sum(s2);
}

inline void dot32_e3_w2_4(uint a, uint b, uint d, const device half4* xp0, const device half4* xp1,
                          const device half4* xp2, const device half4* xp3,
                          thread float& d0, thread float& xs0, thread float& d1, thread float& xs1,
                          thread float& d2, thread float& xs2, thread float& d3, thread float& xs3) {
    half4 a0 = 0.0h, s0 = 0.0h, a1 = 0.0h, s1 = 0.0h, a2 = 0.0h, s2 = 0.0h, a3 = 0.0h, s3 = 0.0h;
    #define W3S4(idx) { half4 w = UNPACK3_##idx(a,b,d); \
        half4 v0 = xp0[idx]; s0 += v0; a0 = fma(v0, w, a0); \
        half4 v1 = xp1[idx]; s1 += v1; a1 = fma(v1, w, a1); \
        half4 v2 = xp2[idx]; s2 += v2; a2 = fma(v2, w, a2); \
        half4 v3 = xp3[idx]; s3 += v3; a3 = fma(v3, w, a3); }
    W3S4(0); W3S4(1); W3S4(2); W3S4(3); W3S4(4); W3S4(5); W3S4(6); W3S4(7);
    #undef W3S4
    d0 = h4sum(a0); xs0 = h4sum(s0); d1 = h4sum(a1); xs1 = h4sum(s1);
    d2 = h4sum(a2); xs2 = h4sum(s2); d3 = h4sum(a3); xs3 = h4sum(s3);
}

// 12a. T=1 Fast Path W13 + Softcapped SwiGLU — 8-lane subgroup (EXACT 72/8=9 iters, 0% idle!)
// Grid: (72, 8, 1), TG: (128, 1, 1) -> 16 (gate, up) pairs/TG x 72 = 1152!
struct MoeParams {
    uint T;
    uint save_hist;
    float gcap;
    float ucap;
    float conv_scale;
};

kernel void inkling2_moe_3bit_w13_t1(
    const device half* x      [[buffer(0)]],
    const device uint* w      [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    const device uint* inds   [[buffer(4)]],
    device half*       out    [[buffer(5)]], // [8, 1152]
    constant MoeParams& p     [[buffer(6)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint N_HALF = 1152u;
    constexpr uint WPR = 216u;
    constexpr uint GPR = 36u;
    constexpr uint HGROUPS = 72u;

    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint out_idx = tgp.x * 16u + sg * 4u + sub_id;
    const uint slot = tgp.y;
    if (out_idx >= N_HALF) return;

    const uint exp_id = inds[slot];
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
    for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
        const uint grp = hg >> 1;
        const uint woff = hg * 3u;
        float dg, du, xhs;
        dot32_e3_dual_1(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u], x4 + hg * 8u, dg, du, xhs);
        g_acc = fma(float(sg_ptr[grp]), dg, fma(float(bg_ptr[grp]), xhs, g_acc));
        u_acc = fma(float(su_ptr[grp]), du, fma(float(bu_ptr[grp]), xhs, u_acc));
    }
    const float gt = sub8_sum(g_acc);
    const float ut = sub8_sum(u_acc);
    if (sub_l == 0u) {
        out[slot * N_HALF + out_idx] = half(inkling2_swiglu(gt, ut, p.gcap, p.ucap));
    }
}

// 12b. T=1 ULTRA-FUSED W2 + Weighted Sum + MLP Short-Conv + Residual — 8-lane coalesced!
// 16 rows/TG (144 TGs x 128 threads = 18,432 threads), 96B coalesced loads/row -> ~95 GB/s!
kernel void inkling2_moe_3bit_w2_conv_resid_t1(
    const device half*  act      [[buffer(0)]], // [8, 1152]
    const device uint*  w        [[buffer(1)]],
    const device half*  scales   [[buffer(2)]],
    const device half*  biases   [[buffer(3)]],
    const device uint*  inds     [[buffer(4)]], // [8]
    const device float* weights  [[buffer(5)]], // [8]
    const device float* mlp_conv [[buffer(6)]], // [2304, 4]
    device float*       state    [[buffer(7)]], // [3, 2304]
    const device float* residual [[buffer(8)]], // [2304]
    device half*        h_out    [[buffer(9)]], // [2304]
    constant MoeParams& p        [[buffer(10)]],
    uint tgp  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K_DIM = 1152u;
    constexpr uint H_DIM = 2304u;
    constexpr uint WPR = 108u;
    constexpr uint GPR = 18u;
    constexpr uint HGROUPS = 36u;

    const uint sub_id = lane >> 3;  // 0..3 (4 rows per SG x 4 SGs = 16 rows/TG)
    const uint sub_l  = lane & 7u;  // 0..7 (8 lanes per row)
    const uint out_c = tgp * 16u + sg * 4u + sub_id;
    if (out_c >= H_DIM) return;

    float moe_acc = 0.0f;
    for (uint slot = 0u; slot < 8u; ++slot) {
        const uint exp_id = inds[slot];
        const size_t row = size_t(exp_id) * H_DIM + out_c;
        const device uint*  wp = w + row * WPR;
        const device half*  sp = scales + row * GPR;
        const device half*  bp = biases + row * GPR;
        const device half4* a4 = reinterpret_cast<const device half4*>(act + slot * K_DIM);

        float acc = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1;
            const uint woff = hg * 3u;
            float d32, xhs;
            dot32_e3_w2_1(wp[woff], wp[woff+1u], wp[woff+2u], a4 + hg * 8u, d32, xhs);
            acc = fma(float(sp[grp]), d32, fma(float(bp[grp]), xhs, acc));
        }
        const float tot = sub8_sum(acc);
        if (sub_l == 0u) {
            moe_acc = fma(weights[slot], tot, moe_acc);
        }
    }

    if (sub_l == 0u) {
        const float x = float(half(moe_acc));
        const float s0 = state[0u * H_DIM + out_c];
        const float s1 = state[1u * H_DIM + out_c];
        const float s2 = state[2u * H_DIM + out_c];
        const device float* cw = mlp_conv + size_t(out_c) * 4u;
        const float conv = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * x;
        const float o = float(half((conv + x) * p.conv_scale));
        h_out[out_c] = half(residual[out_c] + o);
        state[0u * H_DIM + out_c] = s1;
        state[1u * H_DIM + out_c] = s2;
        state[2u * H_DIM + out_c] = x;
    }
}

// 12c. GPU Expert Segment Builder for T >= 2 (builds expert-grouped segments of max 4 tokens!)
// Grid: (1, 1, 1), TG: (128, 1, 1) — takes ~3 us!
kernel void inkling2_moe_build_segments(
    const device uint* inds         [[buffer(0)]], // [T, 8]
    device uint*       expert_ids   [[buffer(1)]], // [T*8]
    device uint*       seg_starts   [[buffer(2)]], // [T*8]
    device uint*       seg_ends     [[buffer(3)]], // [T*8]
    device uint*       tok_indices  [[buffer(4)]], // [T*8]
    device uint*       pair_out_idx [[buffer(5)]], // [T*8]
    device uint*       meta         [[buffer(6)]], // [1] -> num_segs
    constant uint&     T            [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uint counts[128];
    threadgroup uint offsets[128];
    threadgroup uint n_segs[128];
    threadgroup uint seg_off[128];

    const uint P = T * 8u;
    uint c = 0u;
    for (uint i = 0u; i < P; ++i) {
        if (inds[i] == tid) ++c;
    }
    counts[tid] = c;
    n_segs[tid] = (c + 3u) >> 2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint po = 0u, so = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            offsets[e] = po;
            seg_off[e] = so;
            po += counts[e];
            so += n_segs[e];
        }
        meta[0] = so;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c > 0u) {
        uint pos = offsets[tid];
        for (uint i = 0u; i < P; ++i) {
            if (inds[i] == tid) {
                tok_indices[pos] = i >> 3;
                pair_out_idx[pos] = i;
                ++pos;
            }
        }
        uint sb = seg_off[tid];
        uint base = offsets[tid];
        uint ns = n_segs[tid];
        for (uint s = 0u; s < ns; ++s) {
            uint st = base + s * 4u;
            uint en = min(st + 4u, base + c);
            expert_ids[sb + s] = tid;
            seg_starts[sb + s] = st;
            seg_ends[sb + s] = en;
        }
    }
}

// 12d. T >= 2 Expert-Grouped W13 + SwiGLU — 8-lane coalesced (72 TGs x max_segs, 0% idle!)
kernel void inkling2_moe_3bit_w13_grouped(
    const device half* x            [[buffer(0)]],
    const device uint* w            [[buffer(1)]],
    const device half* scales       [[buffer(2)]],
    const device half* biases       [[buffer(3)]],
    const device uint* expert_ids   [[buffer(4)]],
    const device uint* seg_starts   [[buffer(5)]],
    const device uint* seg_ends     [[buffer(6)]],
    const device uint* tok_indices  [[buffer(7)]],
    const device uint* pair_out_idx [[buffer(8)]],
    const device uint* meta         [[buffer(9)]],
    device half*       out          [[buffer(10)]], // [T*8, 1152]
    constant MoeParams& p           [[buffer(11)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K_H4 = 2304u / 4u;
    constexpr uint N_HALF = 1152u;
    constexpr uint WPR = 216u;
    constexpr uint GPR = 36u;
    constexpr uint HGROUPS = 72u;

    const uint u_idx = tgp.y;
    if (u_idx >= meta[0]) return;
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint out_idx = tgp.x * 16u + sg * 4u + sub_id;
    if (out_idx >= N_HALF) return;

    const uint exp_id  = expert_ids[u_idx];
    const uint p_start = seg_starts[u_idx];
    const uint count   = seg_ends[u_idx] - p_start;

    const size_t row_g = size_t(exp_id) * (2u * N_HALF) + (2u * out_idx);
    const size_t row_u = row_g + 1u;

    const device uint*  wg = w + row_g * WPR;
    const device uint*  wu = w + row_u * WPR;
    const device half*  sg_ptr = scales + row_g * GPR;
    const device half*  bg_ptr = biases + row_g * GPR;
    const device half*  su_ptr = scales + row_u * GPR;
    const device half*  bu_ptr = biases + row_u * GPR;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    if (count == 1u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const uint p0 = pair_out_idx[p_start];
        float g0 = 0.0f, u0 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, woff = hg * 3u;
            float dg0, du0, xs0;
            dot32_e3_dual_1(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u], xp0 + hg*8u, dg0, du0, xs0);
            g0 = fma(float(sg_ptr[grp]), dg0, fma(float(bg_ptr[grp]), xs0, g0));
            u0 = fma(float(su_ptr[grp]), du0, fma(float(bu_ptr[grp]), xs0, u0));
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0);
        if (sub_l == 0u) out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
    } else if (count == 2u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float scg = float(sg_ptr[grp]), big = float(bg_ptr[grp]);
            const float scu = float(su_ptr[grp]), biu = float(bu_ptr[grp]);
            float dg0, du0, xs0, dg1, du1, xs1;
            dot32_e3_dual_2(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u],
                            xp0 + k4, xp1 + k4, dg0, du0, xs0, dg1, du1, xs1);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0), gt1 = sub8_sum(g1), ut1 = sub8_sum(u1);
        if (sub_l == 0u) {
            out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
            out[size_t(p1) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, p.gcap, p.ucap));
        }
    } else if (count == 3u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const device half4* xp2 = x4 + size_t(tok_indices[p_start + 2u]) * K_H4;
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u], p2 = pair_out_idx[p_start + 2u];
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float scg = float(sg_ptr[grp]), big = float(bg_ptr[grp]);
            const float scu = float(su_ptr[grp]), biu = float(bu_ptr[grp]);
            float dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2;
            dot32_e3_dual_3(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u],
                            xp0 + k4, xp1 + k4, xp2 + k4, dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
            g2 = fma(scg, dg2, fma(big, xs2, g2)); u2 = fma(scu, du2, fma(biu, xs2, u2));
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0), gt1 = sub8_sum(g1), ut1 = sub8_sum(u1), gt2 = sub8_sum(g2), ut2 = sub8_sum(u2);
        if (sub_l == 0u) {
            out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
            out[size_t(p1) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, p.gcap, p.ucap));
            out[size_t(p2) * N_HALF + out_idx] = half(inkling2_swiglu(gt2, ut2, p.gcap, p.ucap));
        }
    } else {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const device half4* xp2 = x4 + size_t(tok_indices[p_start + 2u]) * K_H4;
        const device half4* xp3 = x4 + size_t(tok_indices[p_start + 3u]) * K_H4;
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        const uint p2 = pair_out_idx[p_start + 2u], p3 = pair_out_idx[p_start + 3u];
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float scg = float(sg_ptr[grp]), big = float(bg_ptr[grp]);
            const float scu = float(su_ptr[grp]), biu = float(bu_ptr[grp]);
            float dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2, dg3, du3, xs3;
            dot32_e3_dual_4(wg[woff], wg[woff+1u], wg[woff+2u], wu[woff], wu[woff+1u], wu[woff+2u],
                            xp0 + k4, xp1 + k4, xp2 + k4, xp3 + k4,
                            dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2, dg3, du3, xs3);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
            g2 = fma(scg, dg2, fma(big, xs2, g2)); u2 = fma(scu, du2, fma(biu, xs2, u2));
            g3 = fma(scg, dg3, fma(big, xs3, g3)); u3 = fma(scu, du3, fma(biu, xs3, u3));
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0), gt1 = sub8_sum(g1), ut1 = sub8_sum(u1);
        float gt2 = sub8_sum(g2), ut2 = sub8_sum(u2), gt3 = sub8_sum(g3), ut3 = sub8_sum(u3);
        if (sub_l == 0u) {
            out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
            out[size_t(p1) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, p.gcap, p.ucap));
            out[size_t(p2) * N_HALF + out_idx] = half(inkling2_swiglu(gt2, ut2, p.gcap, p.ucap));
            out[size_t(p3) * N_HALF + out_idx] = half(inkling2_swiglu(gt3, ut3, p.gcap, p.ucap));
        }
    }
}

// 12e. T >= 2 Expert-Grouped W2 — 8-lane coalesced (144 TGs x max_segs, ~130 GB/s!)
kernel void inkling2_moe_3bit_w2_grouped(
    const device half* act          [[buffer(0)]], // [T*8, 1152]
    const device uint* w            [[buffer(1)]],
    const device half* scales       [[buffer(2)]],
    const device half* biases       [[buffer(3)]],
    const device uint* expert_ids   [[buffer(4)]],
    const device uint* seg_starts   [[buffer(5)]],
    const device uint* seg_ends     [[buffer(6)]],
    const device uint* pair_out_idx [[buffer(7)]],
    const device uint* meta         [[buffer(8)]],
    device half*       out          [[buffer(9)]], // [T*8, 2304]
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K_H4 = 1152u / 4u;
    constexpr uint H_DIM = 2304u;
    constexpr uint WPR = 108u;
    constexpr uint GPR = 18u;
    constexpr uint HGROUPS = 36u;

    const uint u_idx = tgp.y;
    if (u_idx >= meta[0]) return;
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint out_c = tgp.x * 16u + sg * 4u + sub_id;
    if (out_c >= H_DIM) return;

    const uint exp_id  = expert_ids[u_idx];
    const uint p_start = seg_starts[u_idx];
    const uint count   = seg_ends[u_idx] - p_start;

    const size_t row = size_t(exp_id) * H_DIM + out_c;
    const device uint*  wp = w + row * WPR;
    const device half*  sp = scales + row * GPR;
    const device half*  bp = biases + row * GPR;
    const device half4* a4 = reinterpret_cast<const device half4*>(act);

    if (count == 1u) {
        const uint p0 = pair_out_idx[p_start];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        float a0 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, woff = hg * 3u;
            float d0, xs0;
            dot32_e3_w2_1(wp[woff], wp[woff+1u], wp[woff+2u], xp0 + hg*8u, d0, xs0);
            a0 = fma(float(sp[grp]), d0, fma(float(bp[grp]), xs0, a0));
        }
        float t0 = sub8_sum(a0);
        if (sub_l == 0u) out[size_t(p0) * H_DIM + out_c] = half(t0);
    } else if (count == 2u) {
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        const device half4* xp1 = a4 + size_t(p1) * K_H4;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0, xs0, d1, xs1;
            dot32_e3_w2_2(wp[woff], wp[woff+1u], wp[woff+2u], xp0 + k4, xp1 + k4, d0, xs0, d1, xs1);
            a0 = fma(sc, d0, fma(bi, xs0, a0));
            a1 = fma(sc, d1, fma(bi, xs1, a1));
        }
        float t0 = sub8_sum(a0), t1 = sub8_sum(a1);
        if (sub_l == 0u) {
            out[size_t(p0) * H_DIM + out_c] = half(t0);
            out[size_t(p1) * H_DIM + out_c] = half(t1);
        }
    } else if (count == 3u) {
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u], p2 = pair_out_idx[p_start + 2u];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        const device half4* xp1 = a4 + size_t(p1) * K_H4;
        const device half4* xp2 = a4 + size_t(p2) * K_H4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0, xs0, d1, xs1, d2, xs2;
            dot32_e3_w2_3(wp[woff], wp[woff+1u], wp[woff+2u], xp0 + k4, xp1 + k4, xp2 + k4, d0, xs0, d1, xs1, d2, xs2);
            a0 = fma(sc, d0, fma(bi, xs0, a0));
            a1 = fma(sc, d1, fma(bi, xs1, a1));
            a2 = fma(sc, d2, fma(bi, xs2, a2));
        }
        float t0 = sub8_sum(a0), t1 = sub8_sum(a1), t2 = sub8_sum(a2);
        if (sub_l == 0u) {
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
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, woff = hg * 3u, k4 = hg * 8u;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0, xs0, d1, xs1, d2, xs2, d3, xs3;
            dot32_e3_w2_4(wp[woff], wp[woff+1u], wp[woff+2u], xp0 + k4, xp1 + k4, xp2 + k4, xp3 + k4,
                          d0, xs0, d1, xs1, d2, xs2, d3, xs3);
            a0 = fma(sc, d0, fma(bi, xs0, a0));
            a1 = fma(sc, d1, fma(bi, xs1, a1));
            a2 = fma(sc, d2, fma(bi, xs2, a2));
            a3 = fma(sc, d3, fma(bi, xs3, a3));
        }
        float t0 = sub8_sum(a0), t1 = sub8_sum(a1), t2 = sub8_sum(a2), t3 = sub8_sum(a3);
        if (sub_l == 0u) {
            out[size_t(p0) * H_DIM + out_c] = half(t0);
            out[size_t(p1) * H_DIM + out_c] = half(t1);
            out[size_t(p2) * H_DIM + out_c] = half(t2);
            out[size_t(p3) * H_DIM + out_c] = half(t3);
        }
    }
}

// 12f. T >= 2 Fused MoE Weighted Sum + MLP Short-Conv + Residual Add + Verify History
kernel void inkling2_moe_sum_conv_resid(
    const device half*  z_in     [[buffer(0)]], // [T, 8, 2304]
    const device float* weights  [[buffer(1)]], // [T, 8]
    const device float* mlp_conv [[buffer(2)]], // [2304, 4]
    device float*       state    [[buffer(3)]], // [3, 2304]
    const device float* residual [[buffer(4)]], // [T, 2304]
    device half*        h_out    [[buffer(5)]], // [T, 2304]
    device float*       hist_out [[buffer(6)]], // [3 + T, 2304]
    constant MoeParams& p        [[buffer(7)]],
    uint c [[thread_position_in_grid]]
) {
    constexpr uint H_DIM = 2304u;
    if (c >= H_DIM) return;
    float s0 = state[0u * H_DIM + c];
    float s1 = state[1u * H_DIM + c];
    float s2 = state[2u * H_DIM + c];
    if (p.save_hist) {
        hist_out[0u * H_DIM + c] = s0;
        hist_out[1u * H_DIM + c] = s1;
        hist_out[2u * H_DIM + c] = s2;
    }
    const float w0 = mlp_conv[size_t(c) * 4u + 0u];
    const float w1 = mlp_conv[size_t(c) * 4u + 1u];
    const float w2 = mlp_conv[size_t(c) * 4u + 2u];
    const float w3 = mlp_conv[size_t(c) * 4u + 3u];

    for (uint t = 0u; t < p.T; ++t) {
        const device half*  zp = z_in + size_t(t) * 8u * H_DIM + c;
        const device float* wp = weights + size_t(t) * 8u;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            acc = fma(float(zp[k * H_DIM]), wp[k], acc);
        }
        float x = float(half(acc));
        if (p.save_hist) hist_out[size_t(3u + t) * H_DIM + c] = x;
        float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        float o = float(half((conv + x) * p.conv_scale));
        h_out[size_t(t) * H_DIM + c] = half(residual[size_t(t) * H_DIM + c] + o);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    state[0u * H_DIM + c] = s0;
    state[1u * H_DIM + c] = s1;
    state[2u * H_DIM + c] = s2;
}

// ----------------------------------------------------------------------------
// 12g. BASALT / DEEPGEMM BLOCK-INTERLEAVED SUPERBLOCK LAYOUT v2 (3-bit MoE!)
// Eliminates 6 disjoint pointers in W13 -> 1 single contiguous 56B superblock stream!
// Eliminates 3 disjoint pointers in W2  -> 1 single contiguous 28B superblock stream!
// ----------------------------------------------------------------------------
kernel void inkling2_moe_sb3_w13_t1(
    const device half* x      [[buffer(0)]],
    const device uint* sb     [[buffer(1)]], // [128, 1152, 36, 14] u32
    const device uint* inds   [[buffer(2)]],
    device half*       out    [[buffer(3)]], // [8, 1152]
    constant MoeParams& p     [[buffer(4)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint N_HALF = 1152u;
    constexpr uint HGROUPS = 72u;
    constexpr uint ROW_STRIDE = 36u * 14u; // 504 uint32s per (exp, out_idx)

    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint out_idx = tgp.x * 16u + sg * 4u + sub_id;
    const uint slot = tgp.y;
    if (out_idx >= N_HALF) return;

    const uint exp_id = inds[slot];
    const device uint* row_sb = sb + (size_t(exp_id) * N_HALF + out_idx) * ROW_STRIDE;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
        const uint grp = hg >> 1;
        const uint hi  = hg & 1u;
        const device uint* gsb = row_sb + grp * 14u;
        const half2 mg = as_type<half2>(gsb[0]);
        const half2 mu = as_type<half2>(gsb[7]);
        const uint go = 1u + hi * 3u;
        const uint uo = 8u + hi * 3u;
        float dg, du, xhs;
        dot32_e3_dual_1(gsb[go], gsb[go+1u], gsb[go+2u], gsb[uo], gsb[uo+1u], gsb[uo+2u], x4 + hg * 8u, dg, du, xhs);
        g_acc = fma(float(mg.x), dg, fma(float(mg.y), xhs, g_acc));
        u_acc = fma(float(mu.x), du, fma(float(mu.y), xhs, u_acc));
    }
    const float gt = sub8_sum(g_acc);
    const float ut = sub8_sum(u_acc);
    if (sub_l == 0u) {
        out[slot * N_HALF + out_idx] = half(inkling2_swiglu(gt, ut, p.gcap, p.ucap));
    }
}

kernel void inkling2_moe_sb3_w2_conv_resid_t1(
    const device half*  act      [[buffer(0)]], // [8, 1152]
    const device uint*  sb       [[buffer(1)]], // [128, 2304, 18, 7] u32
    const device uint*  inds     [[buffer(2)]], // [8]
    const device float* weights  [[buffer(3)]], // [8]
    const device float* mlp_conv [[buffer(4)]], // [2304, 4]
    device float*       state    [[buffer(5)]], // [3, 2304]
    const device float* residual [[buffer(6)]], // [2304]
    device half*        h_out    [[buffer(7)]], // [2304]
    constant MoeParams& p        [[buffer(8)]],
    uint tgp  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K_DIM = 1152u;
    constexpr uint H_DIM = 2304u;
    constexpr uint HGROUPS = 36u;
    constexpr uint ROW_STRIDE = 18u * 7u; // 126 uint32s per (exp, out_c)

    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint out_c = tgp * 16u + sg * 4u + sub_id;
    if (out_c >= H_DIM) return;

    float moe_acc = 0.0f;
    for (uint slot = 0u; slot < 8u; ++slot) {
        const uint exp_id = inds[slot];
        const device uint* row_sb = sb + (size_t(exp_id) * H_DIM + out_c) * ROW_STRIDE;
        const device half4* a4 = reinterpret_cast<const device half4*>(act + slot * K_DIM);

        float acc = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const device uint* gsb = row_sb + (hg >> 1) * 7u;
            const half2 mb = as_type<half2>(gsb[0]);
            const uint wo = 1u + (hg & 1u) * 3u;
            float d32, xhs;
            dot32_e3_w2_1(gsb[wo], gsb[wo+1u], gsb[wo+2u], a4 + hg * 8u, d32, xhs);
            acc = fma(float(mb.x), d32, fma(float(mb.y), xhs, acc));
        }
        const float tot = sub8_sum(acc);
        if (sub_l == 0u) {
            moe_acc = fma(weights[slot], tot, moe_acc);
        }
    }

    if (sub_l == 0u) {
        const float x = float(half(moe_acc));
        const float s0 = state[0u * H_DIM + out_c];
        const float s1 = state[1u * H_DIM + out_c];
        const float s2 = state[2u * H_DIM + out_c];
        const device float* cw = mlp_conv + size_t(out_c) * 4u;
        const float conv = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * x;
        const float o = float(half((conv + x) * p.conv_scale));
        h_out[out_c] = half(residual[out_c] + o);
        state[0u * H_DIM + out_c] = s1;
        state[1u * H_DIM + out_c] = s2;
        state[2u * H_DIM + out_c] = x;
    }
}

kernel void inkling2_moe_sb3_w13_grouped(
    const device half* x            [[buffer(0)]],
    const device uint* sb           [[buffer(1)]],
    const device uint* expert_ids   [[buffer(2)]],
    const device uint* seg_starts   [[buffer(3)]],
    const device uint* seg_ends     [[buffer(4)]],
    const device uint* tok_indices  [[buffer(5)]],
    const device uint* pair_out_idx [[buffer(6)]],
    const device uint* meta         [[buffer(7)]],
    device half*       out          [[buffer(8)]],
    constant MoeParams& p           [[buffer(9)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K_H4 = 2304u / 4u;
    constexpr uint N_HALF = 1152u;
    constexpr uint HGROUPS = 72u;
    constexpr uint ROW_STRIDE = 36u * 14u;

    const uint u_idx = tgp.y;
    if (u_idx >= meta[0]) return;
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint out_idx = tgp.x * 16u + sg * 4u + sub_id;
    if (out_idx >= N_HALF) return;

    const uint exp_id  = expert_ids[u_idx];
    const uint p_start = seg_starts[u_idx];
    const uint count   = seg_ends[u_idx] - p_start;
    const device uint* row_sb = sb + (size_t(exp_id) * N_HALF + out_idx) * ROW_STRIDE;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    if (count == 1u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const uint p0 = pair_out_idx[p_start];
        float g0 = 0.0f, u0 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const device uint* gsb = row_sb + (hg >> 1) * 14u;
            const half2 mg = as_type<half2>(gsb[0]), mu = as_type<half2>(gsb[7]);
            const uint hi = hg & 1u, go = 1u + hi * 3u, uo = 8u + hi * 3u;
            float dg0, du0, xs0;
            dot32_e3_dual_1(gsb[go], gsb[go+1u], gsb[go+2u], gsb[uo], gsb[uo+1u], gsb[uo+2u], xp0 + hg*8u, dg0, du0, xs0);
            g0 = fma(float(mg.x), dg0, fma(float(mg.y), xs0, g0));
            u0 = fma(float(mu.x), du0, fma(float(mu.y), xs0, u0));
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0);
        if (sub_l == 0u) out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
    } else if (count == 2u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const device uint* gsb = row_sb + (hg >> 1) * 14u;
            const half2 mg = as_type<half2>(gsb[0]), mu = as_type<half2>(gsb[7]);
            const float scg = float(mg.x), big = float(mg.y), scu = float(mu.x), biu = float(mu.y);
            const uint hi = hg & 1u, go = 1u + hi * 3u, uo = 8u + hi * 3u, k4 = hg * 8u;
            float dg0, du0, xs0, dg1, du1, xs1;
            dot32_e3_dual_2(gsb[go], gsb[go+1u], gsb[go+2u], gsb[uo], gsb[uo+1u], gsb[uo+2u],
                            xp0 + k4, xp1 + k4, dg0, du0, xs0, dg1, du1, xs1);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0), gt1 = sub8_sum(g1), ut1 = sub8_sum(u1);
        if (sub_l == 0u) {
            out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
            out[size_t(p1) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, p.gcap, p.ucap));
        }
    } else if (count == 3u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const device half4* xp2 = x4 + size_t(tok_indices[p_start + 2u]) * K_H4;
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u], p2 = pair_out_idx[p_start + 2u];
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const device uint* gsb = row_sb + (hg >> 1) * 14u;
            const half2 mg = as_type<half2>(gsb[0]), mu = as_type<half2>(gsb[7]);
            const float scg = float(mg.x), big = float(mg.y), scu = float(mu.x), biu = float(mu.y);
            const uint hi = hg & 1u, go = 1u + hi * 3u, uo = 8u + hi * 3u, k4 = hg * 8u;
            float dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2;
            dot32_e3_dual_3(gsb[go], gsb[go+1u], gsb[go+2u], gsb[uo], gsb[uo+1u], gsb[uo+2u],
                            xp0 + k4, xp1 + k4, xp2 + k4, dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
            g2 = fma(scg, dg2, fma(big, xs2, g2)); u2 = fma(scu, du2, fma(biu, xs2, u2));
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0), gt1 = sub8_sum(g1), ut1 = sub8_sum(u1), gt2 = sub8_sum(g2), ut2 = sub8_sum(u2);
        if (sub_l == 0u) {
            out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
            out[size_t(p1) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, p.gcap, p.ucap));
            out[size_t(p2) * N_HALF + out_idx] = half(inkling2_swiglu(gt2, ut2, p.gcap, p.ucap));
        }
    } else {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const device half4* xp2 = x4 + size_t(tok_indices[p_start + 2u]) * K_H4;
        const device half4* xp3 = x4 + size_t(tok_indices[p_start + 3u]) * K_H4;
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        const uint p2 = pair_out_idx[p_start + 2u], p3 = pair_out_idx[p_start + 3u];
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const device uint* gsb = row_sb + (hg >> 1) * 14u;
            const half2 mg = as_type<half2>(gsb[0]), mu = as_type<half2>(gsb[7]);
            const float scg = float(mg.x), big = float(mg.y), scu = float(mu.x), biu = float(mu.y);
            const uint hi = hg & 1u, go = 1u + hi * 3u, uo = 8u + hi * 3u, k4 = hg * 8u;
            float dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2, dg3, du3, xs3;
            dot32_e3_dual_4(gsb[go], gsb[go+1u], gsb[go+2u], gsb[uo], gsb[uo+1u], gsb[uo+2u],
                            xp0 + k4, xp1 + k4, xp2 + k4, xp3 + k4,
                            dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2, dg3, du3, xs3);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
            g2 = fma(scg, dg2, fma(big, xs2, g2)); u2 = fma(scu, du2, fma(biu, xs2, u2));
            g3 = fma(scg, dg3, fma(big, xs3, g3)); u3 = fma(scu, du3, fma(biu, xs3, u3));
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0), gt1 = sub8_sum(g1), ut1 = sub8_sum(u1);
        float gt2 = sub8_sum(g2), ut2 = sub8_sum(u2), gt3 = sub8_sum(g3), ut3 = sub8_sum(u3);
        if (sub_l == 0u) {
            out[size_t(p0) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
            out[size_t(p1) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, p.gcap, p.ucap));
            out[size_t(p2) * N_HALF + out_idx] = half(inkling2_swiglu(gt2, ut2, p.gcap, p.ucap));
            out[size_t(p3) * N_HALF + out_idx] = half(inkling2_swiglu(gt3, ut3, p.gcap, p.ucap));
        }
    }
}

kernel void inkling2_moe_sb3_w2_grouped(
    const device half* act          [[buffer(0)]],
    const device uint* sb           [[buffer(1)]],
    const device uint* expert_ids   [[buffer(2)]],
    const device uint* seg_starts   [[buffer(3)]],
    const device uint* seg_ends     [[buffer(4)]],
    const device uint* pair_out_idx [[buffer(5)]],
    const device uint* meta         [[buffer(6)]],
    device half*       out          [[buffer(7)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K_H4 = 1152u / 4u;
    constexpr uint H_DIM = 2304u;
    constexpr uint HGROUPS = 36u;
    constexpr uint ROW_STRIDE = 18u * 7u;

    const uint u_idx = tgp.y;
    if (u_idx >= meta[0]) return;
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint out_c = tgp.x * 16u + sg * 4u + sub_id;
    if (out_c >= H_DIM) return;

    const uint exp_id  = expert_ids[u_idx];
    const uint p_start = seg_starts[u_idx];
    const uint count   = seg_ends[u_idx] - p_start;
    const device uint* row_sb = sb + (size_t(exp_id) * H_DIM + out_c) * ROW_STRIDE;
    const device half4* a4 = reinterpret_cast<const device half4*>(act);

    if (count == 1u) {
        const uint p0 = pair_out_idx[p_start];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        float a0 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const device uint* gsb = row_sb + (hg >> 1) * 7u;
            const half2 mb = as_type<half2>(gsb[0]);
            const uint wo = 1u + (hg & 1u) * 3u;
            float d0, xs0;
            dot32_e3_w2_1(gsb[wo], gsb[wo+1u], gsb[wo+2u], xp0 + hg*8u, d0, xs0);
            a0 = fma(float(mb.x), d0, fma(float(mb.y), xs0, a0));
        }
        float t0 = sub8_sum(a0);
        if (sub_l == 0u) out[size_t(p0) * H_DIM + out_c] = half(t0);
    } else if (count == 2u) {
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        const device half4* xp1 = a4 + size_t(p1) * K_H4;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const device uint* gsb = row_sb + (hg >> 1) * 7u;
            const half2 mb = as_type<half2>(gsb[0]);
            const float sc = float(mb.x), bi = float(mb.y);
            const uint wo = 1u + (hg & 1u) * 3u, k4 = hg * 8u;
            float d0, xs0, d1, xs1;
            dot32_e3_w2_2(gsb[wo], gsb[wo+1u], gsb[wo+2u], xp0 + k4, xp1 + k4, d0, xs0, d1, xs1);
            a0 = fma(sc, d0, fma(bi, xs0, a0));
            a1 = fma(sc, d1, fma(bi, xs1, a1));
        }
        float t0 = sub8_sum(a0), t1 = sub8_sum(a1);
        if (sub_l == 0u) {
            out[size_t(p0) * H_DIM + out_c] = half(t0);
            out[size_t(p1) * H_DIM + out_c] = half(t1);
        }
    } else if (count == 3u) {
        const uint p0 = pair_out_idx[p_start], p1 = pair_out_idx[p_start + 1u], p2 = pair_out_idx[p_start + 2u];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        const device half4* xp1 = a4 + size_t(p1) * K_H4;
        const device half4* xp2 = a4 + size_t(p2) * K_H4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const device uint* gsb = row_sb + (hg >> 1) * 7u;
            const half2 mb = as_type<half2>(gsb[0]);
            const float sc = float(mb.x), bi = float(mb.y);
            const uint wo = 1u + (hg & 1u) * 3u, k4 = hg * 8u;
            float d0, xs0, d1, xs1, d2, xs2;
            dot32_e3_w2_3(gsb[wo], gsb[wo+1u], gsb[wo+2u], xp0 + k4, xp1 + k4, xp2 + k4, d0, xs0, d1, xs1, d2, xs2);
            a0 = fma(sc, d0, fma(bi, xs0, a0));
            a1 = fma(sc, d1, fma(bi, xs1, a1));
            a2 = fma(sc, d2, fma(bi, xs2, a2));
        }
        float t0 = sub8_sum(a0), t1 = sub8_sum(a1), t2 = sub8_sum(a2);
        if (sub_l == 0u) {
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
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const device uint* gsb = row_sb + (hg >> 1) * 7u;
            const half2 mb = as_type<half2>(gsb[0]);
            const float sc = float(mb.x), bi = float(mb.y);
            const uint wo = 1u + (hg & 1u) * 3u, k4 = hg * 8u;
            float d0, xs0, d1, xs1, d2, xs2, d3, xs3;
            dot32_e3_w2_4(gsb[wo], gsb[wo+1u], gsb[wo+2u], xp0 + k4, xp1 + k4, xp2 + k4, xp3 + k4,
                          d0, xs0, d1, xs1, d2, xs2, d3, xs3);
            a0 = fma(sc, d0, fma(bi, xs0, a0));
            a1 = fma(sc, d1, fma(bi, xs1, a1));
            a2 = fma(sc, d2, fma(bi, xs2, a2));
            a3 = fma(sc, d3, fma(bi, xs3, a3));
        }
        float t0 = sub8_sum(a0), t1 = sub8_sum(a1), t2 = sub8_sum(a2), t3 = sub8_sum(a3);
        if (sub_l == 0u) {
            out[size_t(p0) * H_DIM + out_c] = half(t0);
            out[size_t(p1) * H_DIM + out_c] = half(t1);
            out[size_t(p2) * H_DIM + out_c] = half(t2);
            out[size_t(p3) * H_DIM + out_c] = half(t3);
        }
    }
}

// ----------------------------------------------------------------------------
// 13. Fused LM Head (4-bit / 8-bit) + Softcap(30.0) + Unpadded Mask
// ----------------------------------------------------------------------------
// (LmHeadParams declared above section 6d)

// 8-lane subgroup LM Head (16 rows/TG, EXACT 72/8=9 iters, 0% idle lanes!)
kernel void inkling2_lm_head_softcap(
    const device half*  h_in    [[buffer(0)]], // [T, 2304]
    const device uint*  weight  [[buffer(1)]],
    const device half*  scales  [[buffer(2)]],
    const device half*  biases  [[buffer(3)]],
    device float*       logits  [[buffer(4)]], // [T_out, unpadded_vocab]
    constant LmHeadParams& p    [[buffer(5)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row = tgp.x * 16u + sg * 4u + sub_id;
    if (row >= p.unpadded_vocab) return;
    const uint t_out = tgp.y;
    const uint t_in = p.only_last_token ? (p.T - 1u) : t_out;
    if (t_in >= p.T) return;

    const uint HGROUPS = p.K >> 5;
    const device uint4* wp4 = reinterpret_cast<const device uint4*>(weight + size_t(row) * p.wpr);
    const device half*  sp  = scales + size_t(row) * p.gpr;
    const device half*  bp  = biases + size_t(row) * p.gpr;
    const device half4* xp0 = reinterpret_cast<const device half4*>(h_in + size_t(t_in) * p.K);

    float acc = 0.0f;
    if (p.bits == 4u) {
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1;
            float d0, s0;
            dot32_q4_1(wp4[hg], xp0 + hg * 8u, d0, s0);
            acc = fma(float(sp[grp]), d0, fma(float(bp[grp]), s0, acc));
        }
    } else {
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1;
            float d0, s0;
            dot32_q8_1(wp4[hg * 2u], wp4[hg * 2u + 1u], xp0 + hg * 8u, d0, s0);
            acc = fma(float(sp[grp]), d0, fma(float(bp[grp]), s0, acc));
        }
    }
    float val = sub8_sum(acc);
    if (sub_l == 0u) {
        float capped = (p.softcap > 0.0f) ? (metal::precise::tanh(val / p.softcap) * p.softcap) : val;
        logits[size_t(t_out) * p.unpadded_vocab + row] = capped;
    }
}

// Fast 2-stage GPU Argmax over unpadded_vocab (200,058 floats)
// Stage 1: Grid (256, T_out, 1), TG (256, 1, 1) -> 256 partial (val, idx)
// Stage 2: Grid (1, T_out, 1),   TG (256, 1, 1) -> argmax_ids[T_out]
struct ArgmaxParams {
    uint T_out;
    uint V;
};

kernel void inkling2_argmax_stage1(
    const device float* logits   [[buffer(0)]],
    device float*       part_val [[buffer(1)]], // [T_out, 256]
    device uint*        part_idx [[buffer(2)]], // [T_out, 256]
    constant ArgmaxParams& p     [[buffer(3)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint blk = tgp.x;
    const uint t   = tgp.y;
    if (t >= p.T_out) return;
    const device float* row = logits + size_t(t) * p.V;

    float best_v = -INFINITY;
    uint  best_i = 0u;
    const uint stride = 256u * 256u;
    for (uint idx = blk * 256u + tid; idx < p.V; idx += stride) {
        float v = row[idx];
        if (v > best_v) { best_v = v; best_i = idx; }
    }

    float sg_max = simd_max(best_v);
    uint  sg_win = simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    if (lane == 0u) { sm_v[sg] = sg_max; sm_i[sg] = sg_win; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? sm_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
        float top = simd_max(v);
        uint  win = simd_min((v == top) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            part_val[size_t(t) * 256u + blk] = top;
            part_idx[size_t(t) * 256u + blk] = win;
        }
    }
}

kernel void inkling2_argmax_stage2(
    const device float* part_val [[buffer(0)]],
    const device uint*  part_idx [[buffer(1)]],
    device int*         out_ids  [[buffer(2)]],
    constant ArgmaxParams& p     [[buffer(3)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= p.T_out) return;
    float v = part_val[size_t(t) * 256u + tid];
    uint  i = part_idx[size_t(t) * 256u + tid];
    float sg_max = simd_max(v);
    uint  sg_win = simd_min((v == sg_max) ? i : 0xFFFFFFFFu);

    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    if (lane == 0u) { sm_v[sg] = sg_max; sm_i[sg] = sg_win; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float fv = (lane < 8u) ? sm_v[lane] : -INFINITY;
        uint  fi = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
        float top = simd_max(fv);
        uint  win = simd_min((fv == top) ? fi : 0xFFFFFFFFu);
        if (lane == 0u) out_ids[t] = int(win);
    }
}

// ----------------------------------------------------------------------------
// 14. Utility: Unit-RMS copy (for creating bank[1] = unit_rms(h) between loop passes!)
// Grid: (T, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
struct UnitRmsParams {
    uint T;
    uint H;
    float eps;
};

kernel void inkling2_unit_rms_half_to_f32(
    const device half* src   [[buffer(0)]],
    device float*      dst   [[buffer(1)]],
    constant UnitRmsParams& p [[buffer(2)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    const device half* s = src + size_t(t) * p.H;
    device float* d = dst + size_t(t) * p.H;
    threadgroup float sg_sum[8];
    float sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        float v = float(s[h]);
        sq = fma(v, v, sq);
    }
    float sv = simd_sum(sq);
    if (lane == 0u) sg_sum[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_sum[lane] : 0.0f);
        if (lane == 0u) sg_sum[0] = metal::precise::rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint h = tid; h < p.H; h += 256u) {
        d[h] = float(s[h]) * inv;
    }
}

// ----------------------------------------------------------------------------
// 15. Fast Multi-Token LM Head (T=2..8) for Speculative Verify!
// Unpacks each 4-bit lm_head row ONCE for up to 4 tokens in registers -> 4x less BW!
// Grid: (ceil(unpadded_vocab / 4), ceil(T / 4), 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
// 8-lane subgroup Batched LM Head (16 rows/TG, supports up to 8 tokens in ONE pass!)
kernel void inkling2_lm_head_softcap_batched(
    const device half*  h_in    [[buffer(0)]], // [T, 2304]
    const device uint*  weight  [[buffer(1)]],
    const device half*  scales  [[buffer(2)]],
    const device half*  biases  [[buffer(3)]],
    device float*       logits  [[buffer(4)]], // [T, unpadded_vocab]
    constant LmHeadParams& p    [[buffer(5)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row = tgp.x * 16u + sg * 4u + sub_id;
    if (row >= p.unpadded_vocab) return;
    const uint t0 = tgp.y * 8u;
    if (t0 >= p.T) return;
    const uint cnt = min(8u, p.T - t0);

    const uint HGROUPS = p.K >> 5;
    const uint K_H4 = p.K >> 2;
    const device uint4* wp4 = reinterpret_cast<const device uint4*>(weight + size_t(row) * p.wpr);
    const device half*  sp  = scales + size_t(row) * p.gpr;
    const device half*  bp  = biases + size_t(row) * p.gpr;
    const device half4* x4  = reinterpret_cast<const device half4*>(h_in);
    const float cap = p.softcap;

    if (cnt <= 4u) {
        const device half4* xp0 = x4 + size_t(t0) * K_H4;
        const device half4* xp1 = (cnt > 1u) ? (x4 + size_t(t0 + 1u) * K_H4) : xp0;
        const device half4* xp2 = (cnt > 2u) ? (x4 + size_t(t0 + 2u) * K_H4) : xp0;
        const device half4* xp3 = (cnt > 3u) ? (x4 + size_t(t0 + 3u) * K_H4) : xp0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0, s0, d1, s1, d2, s2, d3, s3;
            dot32_q4_4(wp4[hg], xp0 + hg*8u, xp1 + hg*8u, xp2 + hg*8u, xp3 + hg*8u, cnt,
                       d0, s0, d1, s1, d2, s2, d3, s3);
            a0 = fma(sc, d0, fma(bi, s0, a0));
            if (cnt > 1u) a1 = fma(sc, d1, fma(bi, s1, a1));
            if (cnt > 2u) a2 = fma(sc, d2, fma(bi, s2, a2));
            if (cnt > 3u) a3 = fma(sc, d3, fma(bi, s3, a3));
        }
        float v0 = sub8_sum(a0);
        float v1 = (cnt > 1u) ? sub8_sum(a1) : 0.0f;
        float v2 = (cnt > 2u) ? sub8_sum(a2) : 0.0f;
        float v3 = (cnt > 3u) ? sub8_sum(a3) : 0.0f;
        if (sub_l == 0u) {
            logits[size_t(t0) * p.unpadded_vocab + row] = (cap > 0.0f) ? (metal::precise::tanh(v0 / cap) * cap) : v0;
            if (cnt > 1u) logits[size_t(t0 + 1u) * p.unpadded_vocab + row] = (cap > 0.0f) ? (metal::precise::tanh(v1 / cap) * cap) : v1;
            if (cnt > 2u) logits[size_t(t0 + 2u) * p.unpadded_vocab + row] = (cap > 0.0f) ? (metal::precise::tanh(v2 / cap) * cap) : v2;
            if (cnt > 3u) logits[size_t(t0 + 3u) * p.unpadded_vocab + row] = (cap > 0.0f) ? (metal::precise::tanh(v3 / cap) * cap) : v3;
        }
    } else {
        const device half4* xp0 = x4 + size_t(t0+0u) * K_H4;
        const device half4* xp1 = x4 + size_t(t0+1u) * K_H4;
        const device half4* xp2 = x4 + size_t(t0+2u) * K_H4;
        const device half4* xp3 = x4 + size_t(t0+3u) * K_H4;
        const device half4* xp4 = x4 + size_t(t0+4u) * K_H4;
        const device half4* xp5 = (cnt > 5u) ? (x4 + size_t(t0+5u) * K_H4) : xp0;
        const device half4* xp6 = (cnt > 6u) ? (x4 + size_t(t0+6u) * K_H4) : xp0;
        const device half4* xp7 = (cnt > 7u) ? (x4 + size_t(t0+7u) * K_H4) : xp0;
        float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0,s0,d1,s1,d2,s2,d3,s3,d4,s4,d5,s5,d6,s6,d7,s7;
            dot32_q4_8(wp4[hg], xp0+hg*8u, xp1+hg*8u, xp2+hg*8u, xp3+hg*8u,
                       xp4+hg*8u, xp5+hg*8u, xp6+hg*8u, xp7+hg*8u, cnt,
                       d0,s0,d1,s1,d2,s2,d3,s3,d4,s4,d5,s5,d6,s6,d7,s7);
            a0=fma(sc,d0,fma(bi,s0,a0)); a1=fma(sc,d1,fma(bi,s1,a1));
            a2=fma(sc,d2,fma(bi,s2,a2)); a3=fma(sc,d3,fma(bi,s3,a3));
            a4=fma(sc,d4,fma(bi,s4,a4));
            if (cnt > 5u) a5=fma(sc,d5,fma(bi,s5,a5));
            if (cnt > 6u) a6=fma(sc,d6,fma(bi,s6,a6));
            if (cnt > 7u) a7=fma(sc,d7,fma(bi,s7,a7));
        }
        float v0=sub8_sum(a0), v1=sub8_sum(a1), v2=sub8_sum(a2), v3=sub8_sum(a3), v4=sub8_sum(a4);
        float v5=(cnt>5u)?sub8_sum(a5):0, v6=(cnt>6u)?sub8_sum(a6):0, v7=(cnt>7u)?sub8_sum(a7):0;
        if (sub_l == 0u) {
            logits[size_t(t0+0u)*p.unpadded_vocab+row]=(cap>0.0f)?(metal::precise::tanh(v0/cap)*cap):v0;
            logits[size_t(t0+1u)*p.unpadded_vocab+row]=(cap>0.0f)?(metal::precise::tanh(v1/cap)*cap):v1;
            logits[size_t(t0+2u)*p.unpadded_vocab+row]=(cap>0.0f)?(metal::precise::tanh(v2/cap)*cap):v2;
            logits[size_t(t0+3u)*p.unpadded_vocab+row]=(cap>0.0f)?(metal::precise::tanh(v3/cap)*cap):v3;
            logits[size_t(t0+4u)*p.unpadded_vocab+row]=(cap>0.0f)?(metal::precise::tanh(v4/cap)*cap):v4;
            if (cnt > 5u) logits[size_t(t0+5u)*p.unpadded_vocab+row]=(cap>0.0f)?(metal::precise::tanh(v5/cap)*cap):v5;
            if (cnt > 6u) logits[size_t(t0+6u)*p.unpadded_vocab+row]=(cap>0.0f)?(metal::precise::tanh(v6/cap)*cap):v6;
            if (cnt > 7u) logits[size_t(t0+7u)*p.unpadded_vocab+row]=(cap>0.0f)?(metal::precise::tanh(v7/cap)*cap):v7;
        }
    }
}

// ----------------------------------------------------------------------------
// 16. Tiny In-Encoder Copy Helpers (avoids breaking MTLComputeCommandEncoder!)
// ----------------------------------------------------------------------------
kernel void inkling2_copy_half(
    const device half* src [[buffer(0)]],
    device half*       dst [[buffer(1)]],
    constant uint&     N   [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < N) dst[idx] = src[idx];
}

kernel void inkling2_copy_f32(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < N) dst[idx] = src[idx];
}

// ============================================================================
// 17. Ultra-Fast 2-bit Affine MoE Kernels (8-lane coalesced, 0-spill half4!)
//     2 bits/weight -> 16 weights/uint32 -> 32 weights = uint2 (8 bytes)!
//     W13 WPR = 144, W2 WPR = 72 -> 33% less expert DRAM traffic than 3-bit!
// ============================================================================
#define UNPACK2_W(w, sh) half4(half(((w)>>(sh))&3u), half(((w)>>((sh)+2u))&3u), half(((w)>>((sh)+4u))&3u), half(((w)>>((sh)+6u))&3u))

inline void dot32_e2_dual_1(
    uint2 wg, uint2 wu, const device half4* xp0,
    thread float& dg0, thread float& du0, thread float& xs0
) {
    half4 ag0 = 0.0h, au0 = 0.0h, sx0 = 0.0h;
    #define S2D1(word_g, word_u, sh, idx) { \
        half4 g = UNPACK2_W(word_g, sh); half4 u = UNPACK2_W(word_u, sh); \
        half4 v0 = xp0[idx]; sx0 += v0; ag0 = fma(v0, g, ag0); au0 = fma(v0, u, au0); \
    }
    S2D1(wg.x, wu.x,  0u, 0); S2D1(wg.x, wu.x,  8u, 1); S2D1(wg.x, wu.x, 16u, 2); S2D1(wg.x, wu.x, 24u, 3);
    S2D1(wg.y, wu.y,  0u, 4); S2D1(wg.y, wu.y,  8u, 5); S2D1(wg.y, wu.y, 16u, 6); S2D1(wg.y, wu.y, 24u, 7);
    #undef S2D1
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
}

inline void dot32_e2_dual_4(
    uint2 wg, uint2 wu,
    const device half4* xp0, const device half4* xp1,
    const device half4* xp2, const device half4* xp3, uint cnt,
    thread float& dg0, thread float& du0, thread float& xs0,
    thread float& dg1, thread float& du1, thread float& xs1,
    thread float& dg2, thread float& du2, thread float& xs2,
    thread float& dg3, thread float& du3, thread float& xs3
) {
    half4 ag0=0.0h, au0=0.0h, sx0=0.0h, ag1=0.0h, au1=0.0h, sx1=0.0h;
    half4 ag2=0.0h, au2=0.0h, sx2=0.0h, ag3=0.0h, au3=0.0h, sx3=0.0h;
    #define S2D4(word_g, word_u, sh, idx) { \
        half4 g = UNPACK2_W(word_g, sh); half4 u = UNPACK2_W(word_u, sh); \
        { half4 v = xp0[idx]; sx0 += v; ag0 = fma(v, g, ag0); au0 = fma(v, u, au0); } \
        if (cnt > 1u) { half4 v = xp1[idx]; sx1 += v; ag1 = fma(v, g, ag1); au1 = fma(v, u, au1); } \
        if (cnt > 2u) { half4 v = xp2[idx]; sx2 += v; ag2 = fma(v, g, ag2); au2 = fma(v, u, au2); } \
        if (cnt > 3u) { half4 v = xp3[idx]; sx3 += v; ag3 = fma(v, g, ag3); au3 = fma(v, u, au3); } \
    }
    S2D4(wg.x, wu.x,  0u, 0); S2D4(wg.x, wu.x,  8u, 1); S2D4(wg.x, wu.x, 16u, 2); S2D4(wg.x, wu.x, 24u, 3);
    S2D4(wg.y, wu.y,  0u, 4); S2D4(wg.y, wu.y,  8u, 5); S2D4(wg.y, wu.y, 16u, 6); S2D4(wg.y, wu.y, 24u, 7);
    #undef S2D4
    dg0 = h4sum(ag0); du0 = h4sum(au0); xs0 = h4sum(sx0);
    dg1 = h4sum(ag1); du1 = h4sum(au1); xs1 = h4sum(sx1);
    dg2 = h4sum(ag2); du2 = h4sum(au2); xs2 = h4sum(sx2);
    dg3 = h4sum(ag3); du3 = h4sum(au3); xs3 = h4sum(sx3);
}

inline void dot32_e2_w2_1(uint2 w, const device half4* xp0, thread float& d0, thread float& xs0) {
    half4 a0 = 0.0h, s0 = 0.0h;
    #define W2S1(word, sh, idx) { half4 wv = UNPACK2_W(word, sh); half4 v = xp0[idx]; s0 += v; a0 = fma(v, wv, a0); }
    W2S1(w.x,  0u, 0); W2S1(w.x,  8u, 1); W2S1(w.x, 16u, 2); W2S1(w.x, 24u, 3);
    W2S1(w.y,  0u, 4); W2S1(w.y,  8u, 5); W2S1(w.y, 16u, 6); W2S1(w.y, 24u, 7);
    #undef W2S1
    d0 = h4sum(a0); xs0 = h4sum(s0);
}

inline void dot32_e2_w2_4(
    uint2 w,
    const device half4* xp0, const device half4* xp1,
    const device half4* xp2, const device half4* xp3, uint cnt,
    thread float& d0, thread float& s0, thread float& d1, thread float& s1,
    thread float& d2, thread float& s2, thread float& d3, thread float& s3
) {
    half4 a0=0.0h, x0=0.0h, a1=0.0h, x1=0.0h, a2=0.0h, x2=0.0h, a3=0.0h, x3=0.0h;
    #define W2S4(word, sh, idx) { \
        half4 wv = UNPACK2_W(word, sh); \
        { half4 v = xp0[idx]; x0 += v; a0 = fma(v, wv, a0); } \
        if (cnt > 1u) { half4 v = xp1[idx]; x1 += v; a1 = fma(v, wv, a1); } \
        if (cnt > 2u) { half4 v = xp2[idx]; x2 += v; a2 = fma(v, wv, a2); } \
        if (cnt > 3u) { half4 v = xp3[idx]; x3 += v; a3 = fma(v, wv, a3); } \
    }
    W2S4(w.x,  0u, 0); W2S4(w.x,  8u, 1); W2S4(w.x, 16u, 2); W2S4(w.x, 24u, 3);
    W2S4(w.y,  0u, 4); W2S4(w.y,  8u, 5); W2S4(w.y, 16u, 6); W2S4(w.y, 24u, 7);
    #undef W2S4
    d0 = h4sum(a0); s0 = h4sum(x0); d1 = h4sum(a1); s1 = h4sum(x1);
    d2 = h4sum(a2); s2 = h4sum(x2); d3 = h4sum(a3); s3 = h4sum(x3);
}

kernel void inkling2_moe_2bit_w13_t1(
    const device half* x      [[buffer(0)]],
    const device uint* w      [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    const device uint* inds   [[buffer(4)]],
    device half*       out    [[buffer(5)]],
    constant MoeParams& p     [[buffer(6)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    // 16-lane subgroup (16 x 8B uint2 = 128B = 100% M5 cache line coalescing!)
    // 2 rows/SG x 4 SGs = 8 rows/TG -> 144 x 8 = 1,152 TGs!
    constexpr uint N_HALF = 1152u, WPR2 = 72u, GPR = 36u, HGROUPS = 72u;
    const uint sub_id = lane >> 4, sub_l = lane & 15u;
    const uint out_idx = tgp.x * 8u + sg * 2u + sub_id;
    const uint slot = tgp.y;
    if (out_idx >= N_HALF) return;

    const uint exp_id = inds[slot];
    const size_t row_g = size_t(exp_id) * (2u * N_HALF) + (2u * out_idx);
    const size_t row_u = row_g + 1u;
    const device uint2* wg = reinterpret_cast<const device uint2*>(w) + row_g * WPR2;
    const device uint2* wu = reinterpret_cast<const device uint2*>(w) + row_u * WPR2;
    const device half* sg_ptr = scales + row_g * GPR;
    const device half* bg_ptr = biases + row_g * GPR;
    const device half* su_ptr = scales + row_u * GPR;
    const device half* bu_ptr = biases + row_u * GPR;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint hg = sub_l; hg < HGROUPS; hg += 16u) {
        const uint grp = hg >> 1;
        float dg, du, xhs;
        dot32_e2_dual_1(wg[hg], wu[hg], x4 + hg * 8u, dg, du, xhs);
        g_acc = fma(float(sg_ptr[grp]), dg, fma(float(bg_ptr[grp]), xhs, g_acc));
        u_acc = fma(float(su_ptr[grp]), du, fma(float(bu_ptr[grp]), xhs, u_acc));
    }
    float gt = sub16_sum(g_acc), ut = sub16_sum(u_acc);
    if (sub_l == 0u) out[slot * N_HALF + out_idx] = half(inkling2_swiglu(gt, ut, p.gcap, p.ucap));
}

kernel void inkling2_moe_2bit_w2_conv_resid_t1(
    const device half*  act      [[buffer(0)]],
    const device uint*  w        [[buffer(1)]],
    const device half*  scales   [[buffer(2)]],
    const device half*  biases   [[buffer(3)]],
    const device uint*  inds     [[buffer(4)]],
    const device float* weights  [[buffer(5)]],
    const device float* mlp_conv [[buffer(6)]],
    device float*       state    [[buffer(7)]],
    const device float* residual [[buffer(8)]],
    device half*        h_out    [[buffer(9)]],
    constant MoeParams& p        [[buffer(10)]],
    uint tgp  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 16-lane subgroup (128B coalesced!) -> 8 rows/TG -> 288 TGs (2x better latency hiding!)
    constexpr uint K_DIM = 1152u, H_DIM = 2304u, WPR2 = 36u, GPR = 18u, HGROUPS = 36u;
    const uint sub_id = lane >> 4, sub_l = lane & 15u;
    const uint out_c = tgp * 8u + sg * 2u + sub_id;
    if (out_c >= H_DIM) return;

    float moe_acc = 0.0f;
    for (uint slot = 0u; slot < 8u; ++slot) {
        const uint exp_id = inds[slot];
        const size_t row = size_t(exp_id) * H_DIM + out_c;
        const device uint2* wp = reinterpret_cast<const device uint2*>(w) + row * WPR2;
        const device half* sp = scales + row * GPR;
        const device half* bp = biases + row * GPR;
        const device half4* a4 = reinterpret_cast<const device half4*>(act + slot * K_DIM);
        float acc = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 16u) {
            const uint grp = hg >> 1;
            float d32, xhs;
            dot32_e2_w2_1(wp[hg], a4 + hg * 8u, d32, xhs);
            acc = fma(float(sp[grp]), d32, fma(float(bp[grp]), xhs, acc));
        }
        float tot = sub16_sum(acc);
        if (sub_l == 0u) moe_acc = fma(weights[slot], tot, moe_acc);
    }
    if (sub_l == 0u) {
        const float x = float(half(moe_acc));
        const float s0 = state[0u * H_DIM + out_c], s1 = state[1u * H_DIM + out_c], s2 = state[2u * H_DIM + out_c];
        const device float* cw = mlp_conv + size_t(out_c) * 4u;
        const float o = float(half((cw[0]*s0 + cw[1]*s1 + cw[2]*s2 + cw[3]*x + x) * p.conv_scale));
        h_out[out_c] = half(residual[out_c] + o);
        state[0u * H_DIM + out_c] = s1; state[1u * H_DIM + out_c] = s2; state[2u * H_DIM + out_c] = x;
    }
}

kernel void inkling2_moe_2bit_w13_grouped(
    const device half* x            [[buffer(0)]],
    const device uint* w            [[buffer(1)]],
    const device half* scales       [[buffer(2)]],
    const device half* biases       [[buffer(3)]],
    const device uint* expert_ids   [[buffer(4)]],
    const device uint* seg_starts   [[buffer(5)]],
    const device uint* seg_ends     [[buffer(6)]],
    const device uint* tok_indices  [[buffer(7)]],
    const device uint* pair_out_idx [[buffer(8)]],
    const device uint* meta         [[buffer(9)]],
    device half*       out          [[buffer(10)]],
    constant MoeParams& p           [[buffer(11)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K_H4 = 2304u / 4u, N_HALF = 1152u, WPR2 = 72u, GPR = 36u, HGROUPS = 72u;
    const uint u_idx = tgp.y;
    if (u_idx >= meta[0]) return;
    const uint sub_id = lane >> 3, sub_l = lane & 7u;
    const uint out_idx = tgp.x * 16u + sg * 4u + sub_id;
    if (out_idx >= N_HALF) return;

    const uint exp_id = expert_ids[u_idx], p_start = seg_starts[u_idx], cnt = seg_ends[u_idx] - p_start;
    const size_t row_g = size_t(exp_id) * (2u * N_HALF) + (2u * out_idx), row_u = row_g + 1u;
    const device uint2* wg = reinterpret_cast<const device uint2*>(w) + row_g * WPR2;
    const device uint2* wu = reinterpret_cast<const device uint2*>(w) + row_u * WPR2;
    const device half* sg_ptr = scales + row_g * GPR; const device half* bg_ptr = biases + row_g * GPR;
    const device half* su_ptr = scales + row_u * GPR; const device half* bu_ptr = biases + row_u * GPR;
    const device half4* x4 = reinterpret_cast<const device half4*>(x);

    if (cnt == 1u) {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        float g0 = 0.0f, u0 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1;
            float dg0, du0, xs0;
            dot32_e2_dual_1(wg[hg], wu[hg], xp0 + hg*8u, dg0, du0, xs0);
            g0 = fma(float(sg_ptr[grp]), dg0, fma(float(bg_ptr[grp]), xs0, g0));
            u0 = fma(float(su_ptr[grp]), du0, fma(float(bu_ptr[grp]), xs0, u0));
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0);
        if (sub_l == 0u) out[size_t(pair_out_idx[p_start]) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
    } else {
        const device half4* xp0 = x4 + size_t(tok_indices[p_start]) * K_H4;
        const device half4* xp1 = x4 + size_t(tok_indices[p_start + 1u]) * K_H4;
        const device half4* xp2 = (cnt > 2u) ? (x4 + size_t(tok_indices[p_start + 2u]) * K_H4) : xp0;
        const device half4* xp3 = (cnt > 3u) ? (x4 + size_t(tok_indices[p_start + 3u]) * K_H4) : xp0;
        float g0=0, u0=0, g1=0, u1=0, g2=0, u2=0, g3=0, u3=0;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, k4 = hg * 8u;
            const float scg = float(sg_ptr[grp]), big = float(bg_ptr[grp]);
            const float scu = float(su_ptr[grp]), biu = float(bu_ptr[grp]);
            float dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2, dg3, du3, xs3;
            dot32_e2_dual_4(wg[hg], wu[hg], xp0+k4, xp1+k4, xp2+k4, xp3+k4, cnt,
                            dg0, du0, xs0, dg1, du1, xs1, dg2, du2, xs2, dg3, du3, xs3);
            g0 = fma(scg, dg0, fma(big, xs0, g0)); u0 = fma(scu, du0, fma(biu, xs0, u0));
            g1 = fma(scg, dg1, fma(big, xs1, g1)); u1 = fma(scu, du1, fma(biu, xs1, u1));
            if (cnt > 2u) { g2 = fma(scg, dg2, fma(big, xs2, g2)); u2 = fma(scu, du2, fma(biu, xs2, u2)); }
            if (cnt > 3u) { g3 = fma(scg, dg3, fma(big, xs3, g3)); u3 = fma(scu, du3, fma(biu, xs3, u3)); }
        }
        float gt0 = sub8_sum(g0), ut0 = sub8_sum(u0), gt1 = sub8_sum(g1), ut1 = sub8_sum(u1);
        float gt2 = (cnt>2u)?sub8_sum(g2):0, ut2 = (cnt>2u)?sub8_sum(u2):0;
        float gt3 = (cnt>3u)?sub8_sum(g3):0, ut3 = (cnt>3u)?sub8_sum(u3):0;
        if (sub_l == 0u) {
            out[size_t(pair_out_idx[p_start]) * N_HALF + out_idx] = half(inkling2_swiglu(gt0, ut0, p.gcap, p.ucap));
            out[size_t(pair_out_idx[p_start+1u]) * N_HALF + out_idx] = half(inkling2_swiglu(gt1, ut1, p.gcap, p.ucap));
            if (cnt > 2u) out[size_t(pair_out_idx[p_start+2u]) * N_HALF + out_idx] = half(inkling2_swiglu(gt2, ut2, p.gcap, p.ucap));
            if (cnt > 3u) out[size_t(pair_out_idx[p_start+3u]) * N_HALF + out_idx] = half(inkling2_swiglu(gt3, ut3, p.gcap, p.ucap));
        }
    }
}

kernel void inkling2_moe_2bit_w2_grouped(
    const device half* act          [[buffer(0)]],
    const device uint* w            [[buffer(1)]],
    const device half* scales       [[buffer(2)]],
    const device half* biases       [[buffer(3)]],
    const device uint* expert_ids   [[buffer(4)]],
    const device uint* seg_starts   [[buffer(5)]],
    const device uint* seg_ends     [[buffer(6)]],
    const device uint* pair_out_idx [[buffer(7)]],
    const device uint* meta         [[buffer(8)]],
    device half*       out          [[buffer(9)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K_H4 = 1152u / 4u, H_DIM = 2304u, WPR2 = 36u, GPR = 18u, HGROUPS = 36u;
    const uint u_idx = tgp.y;
    if (u_idx >= meta[0]) return;
    const uint sub_id = lane >> 3, sub_l = lane & 7u;
    const uint out_c = tgp.x * 16u + sg * 4u + sub_id;
    if (out_c >= H_DIM) return;

    const uint exp_id = expert_ids[u_idx], p_start = seg_starts[u_idx], cnt = seg_ends[u_idx] - p_start;
    const size_t row = size_t(exp_id) * H_DIM + out_c;
    const device uint2* wp = reinterpret_cast<const device uint2*>(w) + row * WPR2;
    const device half* sp = scales + row * GPR; const device half* bp = biases + row * GPR;
    const device half4* a4 = reinterpret_cast<const device half4*>(act);

    if (cnt == 1u) {
        const uint p0 = pair_out_idx[p_start];
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        float a0 = 0.0f;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1;
            float d0, s0;
            dot32_e2_w2_1(wp[hg], xp0 + hg*8u, d0, s0);
            a0 = fma(float(sp[grp]), d0, fma(float(bp[grp]), s0, a0));
        }
        float t0 = sub8_sum(a0);
        if (sub_l == 0u) out[size_t(p0) * H_DIM + out_c] = half(t0);
    } else {
        const uint p0 = pair_out_idx[p_start];
        const uint p1 = pair_out_idx[p_start+1u];
        const uint p2 = (cnt > 2u) ? pair_out_idx[p_start+2u] : p0;
        const uint p3 = (cnt > 3u) ? pair_out_idx[p_start+3u] : p0;
        const device half4* xp0 = a4 + size_t(p0) * K_H4;
        const device half4* xp1 = a4 + size_t(p1) * K_H4;
        const device half4* xp2 = a4 + size_t(p2) * K_H4;
        const device half4* xp3 = a4 + size_t(p3) * K_H4;
        float a0=0, a1=0, a2=0, a3=0;
        for (uint hg = sub_l; hg < HGROUPS; hg += 8u) {
            const uint grp = hg >> 1, k4 = hg * 8u;
            const float sc = float(sp[grp]), bi = float(bp[grp]);
            float d0, s0, d1, s1, d2, s2, d3, s3;
            dot32_e2_w2_4(wp[hg], xp0+k4, xp1+k4, xp2+k4, xp3+k4, cnt, d0, s0, d1, s1, d2, s2, d3, s3);
            a0 = fma(sc, d0, fma(bi, s0, a0));
            a1 = fma(sc, d1, fma(bi, s1, a1));
            if (cnt > 2u) a2 = fma(sc, d2, fma(bi, s2, a2));
            if (cnt > 3u) a3 = fma(sc, d3, fma(bi, s3, a3));
        }
        float t0 = sub8_sum(a0), t1 = sub8_sum(a1), t2 = (cnt>2u)?sub8_sum(a2):0, t3 = (cnt>3u)?sub8_sum(a3):0;
        if (sub_l == 0u) {
            out[size_t(p0) * H_DIM + out_c] = half(t0);
            out[size_t(p1) * H_DIM + out_c] = half(t1);
            if (cnt > 2u) out[size_t(p2) * H_DIM + out_c] = half(t2);
            if (cnt > 3u) out[size_t(p3) * H_DIM + out_c] = half(t3);
        }
    }
}

// ============================================================================
// 18. Pure Metal 4 Native DFlash2 Block Speculative Drafter Kernels!
//     Runs ALL 5 DFlash2 layers + Target LM Head + Candidate Selector in ~4 ms!
// ============================================================================
struct DfConcatParams {
    uint T;
    uint H;         // 2304
    uint cap_stride;// max_T * H
};

kernel void dflash2_concat_features(
    const device half* cap_in  [[buffer(0)]], // [4, max_T, H]
    device half*       out_cat [[buffer(1)]], // [T, 4 * H]
    constant DfConcatParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint total = p.T * 4u * p.H;
    if (idx >= total) return;
    const uint t = idx / (4u * p.H);
    const uint rem = idx - t * (4u * p.H);
    const uint k = rem / p.H;
    const uint h = rem - k * p.H;
    out_cat[idx] = cap_in[size_t(k) * p.cap_stride + size_t(t) * p.H + h];
}

struct DfNormParams {
    uint T;
    uint H;
    uint in_is_f32;
    uint out_is_f32;
    float eps;
};

kernel void dflash2_rmsnorm(
    const device void*  src    [[buffer(0)]],
    const device float* norm_w [[buffer(1)]],
    device void*        dst    [[buffer(2)]],
    constant DfNormParams& p   [[buffer(3)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    threadgroup float sg_red[8];
    float sq = 0.0f;
    if (p.in_is_f32) {
        const device float* s = reinterpret_cast<const device float*>(src) + size_t(t) * p.H;
        for (uint h = tid; h < p.H; h += 256u) { float v = s[h]; sq = fma(v, v, sq); }
    } else {
        const device half* s = reinterpret_cast<const device half*>(src) + size_t(t) * p.H;
        for (uint h = tid; h < p.H; h += 256u) { float v = float(s[h]); sq = fma(v, v, sq); }
    }
    float sv = simd_sum(sq);
    if (lane == 0u) sg_red[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_red[lane] : 0.0f);
        if (lane == 0u) sg_red[0] = metal::precise::rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_red[0];

    for (uint h = tid; h < p.H; h += 256u) {
        float v = p.in_is_f32
            ? reinterpret_cast<const device float*>(src)[size_t(t) * p.H + h]
            : float(reinterpret_cast<const device half*>(src)[size_t(t) * p.H + h]);
        float o = v * inv * norm_w[h];
        if (p.out_is_f32) reinterpret_cast<device float*>(dst)[size_t(t) * p.H + h] = o;
        else              reinterpret_cast<device half*>(dst)[size_t(t) * p.H + h] = half(o);
    }
}

kernel void dflash2_half_to_f32(
    const device half* src [[buffer(0)]],
    device float*      dst [[buffer(1)]],
    constant uint&     N   [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < N) dst[idx] = float(src[idx]);
}

// Grouped Dynamic Causal Conv (KS=2, GS=16, G=144) — SET=0 prepare (half), SET=1 finish + f32 residual!
struct DfConvParams {
    uint L;         // block_size (4..8)
    uint H;         // 2304
    uint GS;        // 16
    uint G;         // 144
    uint KS;        // 2
    uint set_idx;   // 0 = prepare (writes out_half), 1 = finish + residual (updates h_f32 in-place!)
};

kernel void dflash2_dyn_conv(
    const device half*  x_in     [[buffer(0)]], // [L, H]
    const device half*  dyn_in   [[buffer(1)]], // [L, 2, 2, 144] = [L, 576]
    const device float* base_k   [[buffer(2)]], // [2, 2, H]
    device half*        out_half [[buffer(3)]], // [L, H] if set_idx == 0
    device float*       h_resid  [[buffer(4)]], // [L, H] fp32 residual (added in-place if set_idx == 1)
    constant DfConvParams& p     [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint total = p.L * p.H;
    if (idx >= total) return;
    const uint t = idx / p.H;
    const uint c = idx - t * p.H;
    const uint g = c / p.GS;

    float acc = 0.0f;
    for (uint o = 0u; o < p.KS; ++o) {
        if (t >= o) {
            float xv = float(x_in[size_t(t - o) * p.H + c]);
            float bk = base_k[(p.set_idx * p.KS + o) * p.H + c];
            float dk = float(dyn_in[((t * 2u + p.set_idx) * p.KS + o) * p.G + g]);
            acc += (bk + dk) * xv;
        }
    }
    if (p.set_idx == 0u) {
        out_half[idx] = half(acc);
    } else {
        h_resid[idx] += acc;
    }
}

// Q/K per-head RMSNorm + NeoX RoPE (half-split) + Optional Ring/Linear Store
// Mode 0: Q [L, 32, 128] -> q_norm + RoPE(pos_start + t) -> dst [L, 32, 128]
// Mode 1: K_prop [L, 8, 128] -> k_norm + RoPE(pos_start + t) -> dst [L, 8, 128]
// Mode 2: K_ctx + V_ctx [L, 8, 128] -> k_norm + RoPE(pos_start + t) -> ring_k[slot], ring_v[slot]
struct DfRopeStoreParams {
    uint L;
    uint n_heads;      // 32 for Q, 8 for K
    uint pos_start;
    uint ring_cap;     // 2048
    uint mode;         // 0 = Q, 1 = K_prop, 2 = K_ctx + V_ctx into ring
    float eps;
    float rope_theta;  // 10000.0
};

kernel void dflash2_qk_norm_rope_store(
    const device half*  x_in    [[buffer(0)]], // [L, n_heads * 128]
    const device half*  v_in    [[buffer(1)]], // [L, 8 * 128] (mode 2 only)
    const device float* norm_w  [[buffer(2)]], // [128]
    device half*        k_dst   [[buffer(3)]], // [L or ring_cap, n_heads, 128]
    device half*        v_dst   [[buffer(4)]], // [ring_cap, 8, 128] (mode 2 only)
    constant DfRopeStoreParams& p [[buffer(5)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= p.n_heads || t >= p.L) return;

    const device half* src = x_in + (size_t(t) * p.n_heads + h) * 128u;
    // Each lane handles 2 NeoX pairs: (lane, lane+64) and (lane+32, lane+96)
    const uint i0 = lane;
    const uint i1 = lane + 32u;
    const uint j0 = i0 + 64u;
    const uint j1 = i1 + 64u;

    float a0 = float(src[i0]), b0 = float(src[j0]);
    float a1 = float(src[i1]), b1 = float(src[j1]);
    float sq = simd_sum(a0*a0 + b0*b0 + a1*a1 + b1*b1);
    float inv = metal::precise::rsqrt(sq / 128.0f + p.eps);

    a0 = a0 * inv * norm_w[i0];
    b0 = b0 * inv * norm_w[j0];
    a1 = a1 * inv * norm_w[i1];
    b1 = b1 * inv * norm_w[j1];

    const float pos = float(p.pos_start + t);
    const float freq0 = pos * metal::pow(p.rope_theta, -float(2u * i0) / 128.0f);
    const float freq1 = pos * metal::pow(p.rope_theta, -float(2u * i1) / 128.0f);
    const float c0 = metal::cos(freq0), s0 = metal::sin(freq0);
    const float c1 = metal::cos(freq1), s1 = metal::sin(freq1);

    const uint slot = (p.mode == 2u) ? ((p.pos_start + t) & (p.ring_cap - 1u)) : t;
    device half* dst = k_dst + (size_t(slot) * p.n_heads + h) * 128u;
    dst[i0] = half(a0 * c0 - b0 * s0);
    dst[j0] = half(b0 * c0 + a0 * s0);
    dst[i1] = half(a1 * c1 - b1 * s1);
    dst[j1] = half(b1 * c1 + a1 * s1);

    if (p.mode == 2u) {
        const device half* vs = v_in + (size_t(t) * 8u + h) * 128u;
        device half* vd = v_dst + (size_t(slot) * 8u + h) * 128u;
        vd[i0] = vs[i0]; vd[j0] = vs[j0];
        vd[i1] = vs[i1]; vd[j1] = vs[j1];
    }
}

// Non-causal Sliding-Window Block Attention for DFlash2 (32 Q heads, 8 KV heads, 128D, GQA=4)
// Attends over ring_k/v for positions [k_lo .. ctx_end-1] AND prop_k/v [0 .. L-1]!
// Grid: (32, L, 1), TG: (128, 1, 1) (4 SGs cooperating over keys!)
struct DfAttnParams {
    uint L;            // block_size (4..8)
    uint ctx_end;      // total committed context tokens
    uint ring_cap;     // 2048
    uint window;       // 2047 (window - 1)
    float scale;       // 1 / sqrt(128)
};

kernel void dflash2_block_attn(
    const device half* q_in    [[buffer(0)]], // [L, 32, 128]
    const device half* ring_k  [[buffer(1)]], // [2048, 8, 128]
    const device half* ring_v  [[buffer(2)]], // [2048, 8, 128]
    const device half* prop_k  [[buffer(3)]], // [L, 8, 128]
    const device half* prop_v  [[buffer(4)]], // [L, 8, 128]
    device half*       out_buf [[buffer(5)]], // [L, 32 * 128]
    constant DfAttnParams& p   [[buffer(6)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= 32u || t >= p.L) return;
    const uint hk = h >> 2; // 32 / 8 = 4

    const device half4* q4 = reinterpret_cast<const device half4*>(q_in + (size_t(t) * 32u + h) * 128u);
    const float4 qv = float4(q4[lane]) * p.scale;

    const int k_lo = max(0, int(p.ctx_end) - int(p.window));
    const int n_ctx = int(p.ctx_end) - k_lo;
    const int total_k = n_ctx + int(p.L);
    const uint mask = p.ring_cap - 1u;

    float m = -INFINITY;
    float l = 0.0f;
    float4 o = float4(0.0f);

    for (int ki = int(sg); ki < total_k; ki += 4) {
        const device half4* k4;
        const device half4* v4;
        if (ki < n_ctx) {
            uint slot = uint(k_lo + ki) & mask;
            k4 = reinterpret_cast<const device half4*>(ring_k + (size_t(slot) * 8u + hk) * 128u);
            v4 = reinterpret_cast<const device half4*>(ring_v + (size_t(slot) * 8u + hk) * 128u);
        } else {
            uint bi = uint(ki - n_ctx);
            k4 = reinterpret_cast<const device half4*>(prop_k + (size_t(bi) * 8u + hk) * 128u);
            v4 = reinterpret_cast<const device half4*>(prop_v + (size_t(bi) * 8u + hk) * 128u);
        }
        float4 kv = float4(k4[lane]);
        float score = simd_sum(fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w))));
        float m_new = max(m, score);
        float a = (l > 0.0f) ? metal::exp(m - m_new) : 0.0f;
        float b = metal::exp(score - m_new);
        o = o * a + float4(v4[lane]) * b;
        l = l * a + b;
        m = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_o[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float fm = -INFINITY, fl = 0.0f;
        float4 fo = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            float sl = sm_l[s];
            if (sl > 0.0f) {
                float sm = sm_m[s];
                float m_new = max(fm, sm);
                float a0 = (fl > 0.0f) ? metal::exp(fm - m_new) : 0.0f;
                float a1 = metal::exp(sm - m_new);
                fo = fo * a0 + sm_o[s][lane] * a1;
                fl = fl * a0 + sl * a1;
                fm = m_new;
            }
        }
        device half4* dst = reinterpret_cast<device half4*>(out_buf + (size_t(t) * 32u + h) * 128u);
        dst[lane] = half4(fo * (1.0f / fl));
    }
}

kernel void dflash2_silu_mul(
    const device half* gate [[buffer(0)]],
    const device half* up   [[buffer(1)]],
    device half*       out  [[buffer(2)]],
    constant uint&     N    [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= N) return;
    float g = float(gate[idx]);
    float silu = g / (1.0f + metal::exp(-g));
    out[idx] = half(silu * float(up[idx]));
}

// DFlash2 Top-16 Extraction (Stage 1: 64 blocks x 16 top -> 1024 candidates per pos)
// Grid: (64, P, 1), TG: (256, 1, 1)
struct DfSelectParams {
    uint P;          // draft count (k = block - 1, e.g. 3..7)
    uint V;          // 200058
    uint R;          // 256
    int  anchor_id;
    float softcap;   // 30.0
    uint n_blocks;   // 64 (unfused) or 256 (fused BN=64 lm_head_q4_sgmm_topk16)
};

kernel void dflash2_topk16_stage1(
    const device float* logits    [[buffer(0)]], // [P, V]
    device float*       blk_vals  [[buffer(1)]], // [P, 64, 16]
    device int*         blk_ids   [[buffer(2)]], // [P, 64, 16]
    constant DfSelectParams& p    [[buffer(3)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint blk = tgp.x;
    const uint pos = tgp.y;
    if (pos >= p.P) return;
    const device float* row = logits + size_t(pos) * p.V;

    // Each of 256 threads keeps its own top-1 in registers (wait: to guarantee exact top-16
    // per block, each thread scans its strided slice and finds its top-1; with 256 threads
    // picking 16 winners iteratively — wait: what if 2 top-16 tokens land on same thread?
    // Keep top-2 per thread? Even cleaner: 64 blocks -> each block owns contiguous V/64 (~3126)
    // tokens -> 256 threads each check ~13 tokens -> track top-2 per thread? Even simpler:
    // keep a 256-thread max loop 16 times where winning thread rescans its ~13 tokens!)
    const uint chunk = (p.V + 63u) / 64u;
    const uint b_lo = blk * chunk;
    const uint b_hi = min(p.V, b_lo + chunk);

    float best_v = -INFINITY;
    int   best_i = -1;
    for (uint idx = b_lo + tid; idx < b_hi; idx += 256u) {
        float v = row[idx];
        if (v > best_v) { best_v = v; best_i = int(idx); }
    }

    threadgroup float sm_v[8];
    threadgroup int   sm_i[8];
    threadgroup int   picked[16];

    for (uint k = 0u; k < 16u; ++k) {
        float sg_v = simd_max(best_v);
        uint  sg_i = simd_min((best_v == sg_v && best_i >= 0) ? uint(best_i) : 0xFFFFFFFFu);
        if (lane == 0u) { sm_v[sg] = sg_v; sm_i[sg] = int(sg_i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float fv = (lane < 8u) ? sm_v[lane] : -INFINITY;
            uint  fi = (lane < 8u && sm_i[lane] >= 0) ? uint(sm_i[lane]) : 0xFFFFFFFFu;
            float top = simd_max(fv);
            uint  win = simd_min((fv == top) ? fi : 0xFFFFFFFFu);
            if (lane == 0u) {
                picked[k] = int(win);
                blk_vals[(size_t(pos) * 64u + blk) * 16u + k] = top;
                blk_ids [(size_t(pos) * 64u + blk) * 16u + k] = int(win);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (best_i == picked[k]) {
            // Re-scan this single winning thread's ~13 tokens skipping already picked ones!
            best_v = -INFINITY;
            best_i = -1;
            for (uint idx = b_lo + tid; idx < b_hi; idx += 256u) {
                bool used = false;
                for (uint prev = 0u; prev <= k; ++prev) {
                    if (int(idx) == picked[prev]) { used = true; break; }
                }
                if (!used) {
                    float v = row[idx];
                    if (v > best_v) { best_v = v; best_i = int(idx); }
                }
            }
        }
    }
}

// Stage 2: Merge 64*16=1024 candidates -> exact Top-16 per pos, THEN run exact sequential
// DFlash2 CandidateSelector across p = 0..P-1 using pred_cb & succ_cb!
// Grid: (1, 1, 1), TG: (512, 1, 1) (16 SGs = 1 SG per candidate c in 0..15!)
kernel void dflash2_topk16_stage2_select(
    const device float* blk_vals  [[buffer(0)]], // [P, 1024]
    const device int*   blk_ids   [[buffer(1)]], // [P, 1024]
    const device half*  proj_in   [[buffer(2)]], // [P, 256]
    const device half*  pred_cb   [[buffer(3)]], // [201024, 256]
    const device half*  succ_cb   [[buffer(4)]], // [201024, 256]
    device int*         draft_out [[buffer(5)]], // [P]
    constant DfSelectParams& p    [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_v[16];
    threadgroup int   sm_i[16];
    threadgroup float top_unary[16];
    threadgroup int   top_cand[16];
    threadgroup float cand_scores[16];
    threadgroup int   pred_tok;

    if (tid == 0u) pred_tok = p.anchor_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_cands = p.n_blocks * 16u; // 1024 or 4096
    for (uint pos = 0u; pos < p.P; ++pos) {
        // 512 threads scan total_cands (2 or 8 each) -> pick exact top-16
        const device float* bv = blk_vals + size_t(pos) * total_cands;
        const device int*   bi = blk_ids  + size_t(pos) * total_cands;
        float best_v = -INFINITY;
        int   best_i = -1;
        for (uint idx = tid; idx < total_cands; idx += 512u) {
            float v = bv[idx];
            if (v > best_v) { best_v = v; best_i = bi[idx]; }
        }

        for (uint k = 0u; k < 16u; ++k) {
            float sg_v = simd_max(best_v);
            uint  sg_i = simd_min((best_v == sg_v && best_i >= 0) ? uint(best_i) : 0xFFFFFFFFu);
            if (lane == 0u) { sm_v[sg] = sg_v; sm_i[sg] = int(sg_i); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float fv = (lane < 16u) ? sm_v[lane] : -INFINITY;
                uint  fi = (lane < 16u && sm_i[lane] >= 0) ? uint(sm_i[lane]) : 0xFFFFFFFFu;
                float top = simd_max(fv);
                uint  win = simd_min((fv == top) ? fi : 0xFFFFFFFFu);
                if (lane == 0u) {
                    top_unary[k] = top;
                    top_cand[k]  = int(win);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (best_i == top_cand[k]) {
                // Only the 1 winning thread rescans its 2..8 elements!
                best_v = -INFINITY;
                best_i = -1;
                for (uint idx = tid; idx < total_cands; idx += 512u) {
                    int cid = bi[idx];
                    bool used = false;
                    for (uint prev = 0u; prev <= k; ++prev) {
                        if (cid == top_cand[prev]) { used = true; break; }
                    }
                    if (!used) {
                        float v = bv[idx];
                        if (v > best_v) { best_v = v; best_i = cid; }
                    }
                }
            }
        }

        // Now SG c (0..15) scores candidate top_cand[sg] against pred_tok!
        const int pred = pred_tok;
        const int cid  = top_cand[sg];
        const device half* pc = pred_cb + size_t(pred) * p.R;
        const device half* sc = succ_cb + size_t(cid)  * p.R;
        const device half* pj = proj_in + size_t(pos)  * p.R;
        float acc = 0.0f;
        for (uint d = lane; d < p.R; d += 32u) {
            acc = fma(float(pc[d]) * float(pj[d]), float(sc[d]), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float s = top_unary[sg] + acc;
            if (p.softcap > 0.0f) s = p.softcap * metal::precise::tanh(s / p.softcap);
            cand_scores[sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float s = (lane < 16u) ? cand_scores[lane] : -INFINITY;
            float top = simd_max(s);
            uint  win = simd_min((lane < 16u && s == top) ? lane : 16u);
            if (lane == 0u) {
                int tok = top_cand[win];
                draft_out[pos] = tok;
                pred_tok = tok;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 15. CONTINUOUS BATCHING (C=2..16) + PAGED-KV + MULTI-FAMILY CASCADE KERNELS
//     Directly driven by PagedKVCacheManager (Radix Trie, 32-tok blocks, CoW)
//     and CascadePlanner (up to 8 shared-prefix families) inside inkling2_engine.mm!
// ============================================================================

struct BatchedShortConvParams {
    uint B;              // active batch size (1..16)
    uint C;              // channels (1024 or 2304)
    uint in_stride;
    uint in_col_offset;
    uint has_residual;
    uint out_is_f32;
    uint res_is_f32;
    uint slot_stride_f32; // floats between slot s and s+1 in conv_pool (total_conv_bytes / 4)
    uint state_off_f32;   // offset inside a slot's conv_buf (off_k/v/attn/mlp / 4)
    float scale;
};

// Grid: (ceil(C / 256), B, 1), TG: (256, 1, 1)
kernel void inkling2_short_conv_batched(
    const device half*  x_in      [[buffer(0)]],
    const device float* conv_w    [[buffer(1)]], // [C, 4]
    device float*       conv_pool [[buffer(2)]], // [max_slots, slot_stride_f32]
    const device uint*  seq_slots [[buffer(3)]], // [B]
    const device void*  residual  [[buffer(4)]], // [B, C]
    device half*        out_half  [[buffer(5)]],
    device float*       out_f32   [[buffer(6)]],
    constant BatchedShortConvParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= p.C || b >= p.B) return;

    const uint slot = seq_slots[b];
    device float* state = conv_pool + size_t(slot) * p.slot_stride_f32 + p.state_off_f32;
    float s0 = state[0u * p.C + c];
    float s1 = state[1u * p.C + c];
    float s2 = state[2u * p.C + c];

    const device float* cw = conv_w + size_t(c) * 4u;
    float x = float(x_in[size_t(b) * p.in_stride + p.in_col_offset + c]);
    float conv = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * x;
    float o = float(half((conv + x) * p.scale));
    if (p.has_residual) {
        float r = p.res_is_f32
            ? reinterpret_cast<const device float*>(residual)[size_t(b) * p.C + c]
            : float(reinterpret_cast<const device half*>(residual)[size_t(b) * p.C + c]);
        o = r + o;
    }
    if (p.out_is_f32) out_f32[size_t(b) * p.C + c] = o;
    else              out_half[size_t(b) * p.C + c] = half(o);

    state[0u * p.C + c] = s1;
    state[1u * p.C + c] = s2;
    state[2u * p.C + c] = x;
}

struct BatchedDynConvParams {
    uint B;
    uint C;              // 1024
    uint in_stride;      // 1056
    uint n_kv;           // 8
    uint out_is_f32;
    uint slot_stride_f32;
    uint state_off_f32;
    float scale;
};

// Grid: (4, B, 1), TG: (256, 1, 1)
kernel void inkling2_dynamic_conv_batched(
    const device half*  kv_proj   [[buffer(0)]], // [B, 1056]
    const device float* static_w  [[buffer(1)]], // [4, 1024]
    device float*       conv_pool [[buffer(2)]],
    const device uint*  seq_slots [[buffer(3)]], // [B]
    device half*        out_half  [[buffer(4)]],
    device float*       out_f32   [[buffer(5)]],
    constant BatchedDynConvParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= p.C || b >= p.B) return;

    const uint head = c / (p.C / p.n_kv);
    const uint slot = seq_slots[b];
    device float* state = conv_pool + size_t(slot) * p.slot_stride_f32 + p.state_off_f32;
    float s0 = state[0u * p.C + c];
    float s1 = state[1u * p.C + c];
    float s2 = state[2u * p.C + c];

    const device half* row = kv_proj + size_t(b) * p.in_stride;
    float x = float(row[c]);
    const device half* drow = row + p.C + head * 4u;
    float acc = x  * (static_w[0u * p.C + c] + float(drow[0]))
              + s2 * (static_w[1u * p.C + c] + float(drow[1]))
              + s1 * (static_w[2u * p.C + c] + float(drow[2]))
              + s0 * (static_w[3u * p.C + c] + float(drow[3]));
    float o = float(half((acc + x) * p.scale));
    if (p.out_is_f32) out_f32[size_t(b) * p.C + c] = o;
    else              out_half[size_t(b) * p.C + c] = half(o);

    state[0u * p.C + c] = s1;
    state[1u * p.C + c] = s2;
    state[2u * p.C + c] = x;
}

struct BatchedQkvPostParams {
    uint T;                    // B (batched decode) OR chunk_T (single-seq paged prefill)
    uint is_prefill_single;    // 1 = single sequence at pos_start + t using slot[0] & bt[0]; 0 = B sequences
    uint pos_start;            // used when is_prefill_single == 1
    uint in_stride;            // 8600 sliding, 6552 full
    uint r_col_offset;         // 5120 sliding, 3072 full
    uint is_sliding;           // 1 = per-slot sliding ring (cap=1024), 0 = paged physical pool (32-tok blocks)
    uint kv_format;            // 0 = FP16, 1 = INT8, 2 = NVFP4-E2M1
    uint max_blocks_per_seq;
    float qk_clip;
    float r_clip;
    float log_floor;
    float log_alpha;
};

// Grid: (64, T, 1), TG: (32, 1, 1)
kernel void inkling2_qkv_post_store_batched(
    const device half*  q_proj_out   [[buffer(0)]],
    const device half*  k_conv_out   [[buffer(1)]],
    const device float* v_conv_out   [[buffer(2)]],
    const device float* q_scale      [[buffer(3)]],
    const device float* r_scale      [[buffer(4)]],
    device half*        q_out        [[buffer(5)]],
    device half*        r_out        [[buffer(6)]],
    device uchar*       k_pool       [[buffer(7)]], // sliding: [max_slots*1024, 8, 256B]; full: [num_blks*32, 8, row_bytes]
    device uchar*       v_pool       [[buffer(8)]],
    const device uint*  seq_pos      [[buffer(9)]],  // [B]
    const device uint*  seq_slots    [[buffer(10)]], // [B]
    const device int*   block_tables [[buffer(11)]], // [B, max_blocks_per_seq]
    constant BatchedQkvPostParams& p [[buffer(12)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint task = tgp.x;
    const uint t = tgp.y;
    if (t >= p.T) return;

    const uint b = p.is_prefill_single ? 0u : t;
    const uint pos = p.is_prefill_single ? (p.pos_start + t) : seq_pos[b];
    const uint slot_id = seq_slots[b];

    float tau = 1.0f;
    if (!p.is_sliding) {
        float ratio = max(float(pos + 1u) / p.log_floor, 1.0f);
        tau = 1.0f + p.log_alpha * metal::log(ratio);
    }

    auto resolve_kv_slot = [&]() -> uint {
        if (p.is_sliding) {
            return slot_id * 1024u + (pos & 1023u);
        } else {
            const int phys_blk = block_tables[size_t(b) * p.max_blocks_per_seq + (pos >> 5)];
            return uint(phys_blk) * 32u + (pos & 31u);
        }
    };

    if (task < 24u) {
        const uint h = task;
        const device half*  qp = q_proj_out + size_t(t) * p.in_stride + h * 128u;
        const device float* sp = q_scale + h * 128u;
        float x0 = float(qp[lane * 4u + 0u]) * sp[lane * 4u + 0u];
        float x1 = float(qp[lane * 4u + 1u]) * sp[lane * 4u + 1u];
        float x2 = float(qp[lane * 4u + 2u]) * sp[lane * 4u + 2u];
        float x3 = float(qp[lane * 4u + 3u]) * sp[lane * 4u + 3u];
        float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
        float f = min(p.qk_clip / (metal::precise::sqrt(sq) + 1e-6f), 1.0f);
        device half* dst = q_out + (size_t(t) * 24u + h) * 128u;
        half o0 = half(x0 * f), o1 = half(x1 * f), o2 = half(x2 * f), o3 = half(x3 * f);
        if (!p.is_sliding) {
            o0 = half(float(o0) * tau); o1 = half(float(o1) * tau);
            o2 = half(float(o2) * tau); o3 = half(float(o3) * tau);
        }
        dst[lane * 4u + 0u] = o0; dst[lane * 4u + 1u] = o1;
        dst[lane * 4u + 2u] = o2; dst[lane * 4u + 3u] = o3;
    } else if (task < 32u) {
        const uint hk = task - 24u;
        const device half* kp = k_conv_out + size_t(t) * 1024u + hk * 128u;
        float x0 = float(kp[lane * 4u + 0u]);
        float x1 = float(kp[lane * 4u + 1u]);
        float x2 = float(kp[lane * 4u + 2u]);
        float x3 = float(kp[lane * 4u + 3u]);
        float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
        float f = min(p.qk_clip / (metal::precise::sqrt(sq) + 1e-6f), 1.0f);
        store_kv_head_quant(k_pool, resolve_kv_slot(), hk, p.kv_format, x0 * f, x1 * f, x2 * f, x3 * f, lane);
    } else if (task < 40u) {
        const uint hk = task - 32u;
        const device float* vp = v_conv_out + size_t(t) * 1024u + hk * 128u;
        float x0 = vp[lane * 4u + 0u];
        float x1 = vp[lane * 4u + 1u];
        float x2 = vp[lane * 4u + 2u];
        float x3 = vp[lane * 4u + 3u];
        float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
        float inv = metal::precise::rsqrt(sq / 128.0f + 1e-6f);
        store_kv_head_quant(v_pool, resolve_kv_slot(), hk, p.kv_format, x0 * inv, x1 * inv, x2 * inv, x3 * inv, lane);
    } else {
        const uint h = task - 40u;
        const device half*  rp = q_proj_out + size_t(t) * p.in_stride + p.r_col_offset + h * 16u;
        const device float* sp = r_scale + h * 16u;
        float xv = (lane < 16u) ? (float(rp[lane]) * sp[lane]) : 0.0f;
        float sq = simd_sum(xv * xv);
        float f = min(p.r_clip / (metal::precise::sqrt(sq) + 1e-6f), 1.0f);
        if (lane < 16u) {
            half o = half(xv * f);
            if (!p.is_sliding) o = half(float(o) * tau);
            r_out[(size_t(t) * 24u + h) * 16u + lane] = o;
        }
    }
}

// Multi-Family Cascade Shared-Prefix Attention Phase 1 for Inkling-2-Mini Full Attention!
// Reads each shared 32-token physical KV block ONCE across all sequences in the family!
// Grid: (num_groups, 8, 1), TG: (128, 1, 1)
struct CascadeGroupDesc {
    int ref_seq;
    int shared_blks;
    int row_start;
    int num_rows;
};

struct BatchedCascadePhase1Params {
    uint num_groups;
    uint kv_format;
    uint max_blocks_per_seq;
    uint rel_extent;
    float scale;
};

kernel void inkling2_attn_cascade_prefix_phase1(
    const device half*             q_in         [[buffer(0)]], // [B, 24, 128]
    const device uchar*            k_pool       [[buffer(1)]],
    const device uchar*            v_pool       [[buffer(2)]],
    const device half*             rel_in       [[buffer(3)]], // [B, 24, 1024]
    const device int*              block_tables [[buffer(4)]], // [B, max_blks]
    const device uint*             seq_pos      [[buffer(5)]], // [B]
    const device CascadeGroupDesc* groups       [[buffer(6)]], // [num_groups]
    const device int*              group_seqs   [[buffer(7)]], // packed seq indices
    device float*                  part_m       [[buffer(8)]], // [B, 24]
    device float*                  part_l       [[buffer(9)]], // [B, 24]
    device float4*                 part_o       [[buffer(10)]], // [B, 24, 32] (float4 per lane!)
    constant BatchedCascadePhase1Params& p      [[buffer(11)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint g = tgp.x;
    const uint hk = tgp.y;
    if (g >= p.num_groups || hk >= 8u) return;

    const CascadeGroupDesc grp = groups[g];
    const uint total_q = uint(grp.num_rows) * 3u;
    const device int* ref_bt = block_tables + size_t(grp.ref_seq) * p.max_blocks_per_seq;

    // Initialize partial (m, l, o) for this family's heads
    for (uint qr = sg; qr < total_q; qr += 4u) {
        const uint b = uint(group_seqs[grp.row_start + int(qr / 3u)]);
        const uint h = hk * 3u + (qr % 3u);
        const size_t idx = size_t(b) * 24u + h;
        if (lane == 0u) {
            part_m[idx] = -INFINITY;
            part_l[idx] = 0.0f;
        }
        part_o[idx * 32u + lane] = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 1 physical KV block (32 tokens x 128D) in threadgroup memory ONCE for the whole family!
    threadgroup half Ks[32][128];
    threadgroup half Vs[32][128];

    for (int lb = 0; lb < grp.shared_blks; ++lb) {
        const uint phys_blk = uint(ref_bt[lb]);
        // All 4 SGs cooperate: 32 tokens / 4 SGs = 8 tokens per SG (32 lanes = 4 elems/lane = 128D!)
        for (uint tk = sg; tk < 32u; tk += 4u) {
            const uint kv_slot = phys_blk * 32u + tk;
            float4 kv = load_kv_head_quant(k_pool, kv_slot, hk, p.kv_format, lane);
            float4 vv = load_kv_head_quant(v_pool, kv_slot, hk, p.kv_format, lane);
            Ks[tk][lane * 4u + 0u] = half(kv.x); Ks[tk][lane * 4u + 1u] = half(kv.y);
            Ks[tk][lane * 4u + 2u] = half(kv.z); Ks[tk][lane * 4u + 3u] = half(kv.w);
            Vs[tk][lane * 4u + 0u] = half(vv.x); Vs[tk][lane * 4u + 1u] = half(vv.y);
            Vs[tk][lane * 4u + 2u] = half(vv.z); Vs[tk][lane * 4u + 3u] = half(vv.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Update ALL family query heads from threadgroup Ks/Vs (ZERO DRAM KV traffic!)
        const int kp_base = lb * 32;
        for (uint qr = sg; qr < total_q; qr += 4u) {
            const uint b = uint(group_seqs[grp.row_start + int(qr / 3u)]);
            const uint h = hk * 3u + (qr % 3u);
            const int pos = int(seq_pos[b]);
            const size_t idx = size_t(b) * 24u + h;

            const device half4* q4 = reinterpret_cast<const device half4*>(q_in + idx * 128u);
            const float4 qv = float4(q4[lane]) * p.scale;
            const device half* relp = rel_in + idx * p.rel_extent;

            float m = part_m[idx];
            float l = part_l[idx];
            float4 o = part_o[idx * 32u + lane];

            for (int tk = 0; tk < 32; ++tk) {
                float4 kv = float4(Ks[tk][lane * 4u + 0u], Ks[tk][lane * 4u + 1u],
                                   Ks[tk][lane * 4u + 2u], Ks[tk][lane * 4u + 3u]);
                float score = simd_sum(fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w))));
                const int dist = pos - (kp_base + tk);
                if (dist < int(p.rel_extent)) {
                    score += float(relp[dist]);
                }
                float m_new = max(m, score);
                float alpha = (l > 0.0f) ? metal::exp(m - m_new) : 0.0f;
                float beta  = metal::exp(score - m_new);
                float4 vv = float4(Vs[tk][lane * 4u + 0u], Vs[tk][lane * 4u + 1u],
                                   Vs[tk][lane * 4u + 2u], Vs[tk][lane * 4u + 3u]);
                o = o * alpha + vv * beta;
                l = l * alpha + beta;
                m = m_new;
            }
            if (lane == 0u) {
                part_m[idx] = m;
                part_l[idx] = l;
            }
            part_o[idx * 32u + lane] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct BatchedAttnDecodeParams {
    uint T;                    // B (batched decode) OR chunk_T (single-seq paged prefill)
    uint is_prefill_single;    // 1 = single sequence at pos_start + t; 0 = B concurrent sequences
    uint pos_start;
    uint is_sliding;
    uint kv_format;
    uint window;               // 1024 sliding, 0 full
    uint rel_extent;
    uint in_stride;
    uint gate_col_offset;
    uint sink_col_offset;
    uint max_blocks_per_seq;
    float scale;
};

// Grid: (24, T, 1), TG: (128, 1, 1)
kernel void inkling2_attn_decode_paged_batched(
    const device half*   q_in            [[buffer(0)]],
    const device uchar*  k_pool          [[buffer(1)]],
    const device uchar*  v_pool          [[buffer(2)]],
    const device half*   rel_in          [[buffer(3)]],
    const device half*   q_proj_out      [[buffer(4)]],
    const device uint*   seq_pos         [[buffer(5)]],
    const device uint*   seq_slots       [[buffer(6)]],
    const device int*    block_tables    [[buffer(7)]],
    const device uint*   seq_shared_keys [[buffer(8)]],  // 0 if unshared/sliding; shared_blks*32 if Cascade Phase 1 ran!
    const device float*  part_m          [[buffer(9)]],
    const device float*  part_l          [[buffer(10)]],
    const device float4* part_o          [[buffer(11)]],
    device half*         out_gated       [[buffer(12)]],
    constant BatchedAttnDecodeParams& p  [[buffer(13)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= 24u || t >= p.T) return;

    const uint hk = h / 3u;
    const uint b = p.is_prefill_single ? 0u : t;
    const int pos = int(p.is_prefill_single ? (p.pos_start + t) : seq_pos[b]);
    const uint slot_id = seq_slots[b];
    const uint shared_keys = (!p.is_sliding && !p.is_prefill_single) ? seq_shared_keys[b] : 0u;
    const int k_lo = (p.window > 0u) ? max(0, pos - int(p.window) + 1) : int(shared_keys);
    const int k_hi = pos;

    const device half4* q4 = reinterpret_cast<const device half4*>(q_in + (size_t(t) * 24u + h) * 128u);
    const float4 qv = float4(q4[lane]) * p.scale;
    const device half* relp = rel_in + (size_t(t) * 24u + h) * p.rel_extent;
    const device int* bt = block_tables + size_t(b) * p.max_blocks_per_seq;

    float m = -INFINITY;
    float l = 0.0f;
    float4 o = float4(0.0f);

    for (int kp = k_lo + int(sg); kp <= k_hi; kp += 4) {
        const uint kv_slot = p.is_sliding
            ? (slot_id * 1024u + (uint(kp) & 1023u))
            : (uint(bt[uint(kp) >> 5]) * 32u + (uint(kp) & 31u));
        float4 kv = load_kv_head_quant(k_pool, kv_slot, hk, p.kv_format, lane);
        float score = simd_sum(fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w))));
        const int dist = pos - kp;
        if (dist < int(p.rel_extent)) {
            score += float(relp[dist]);
        }
        float m_new = max(m, score);
        float alpha = (l > 0.0f) ? metal::exp(m - m_new) : 0.0f;
        float beta  = metal::exp(score - m_new);
        float4 vv = load_kv_head_quant(v_pool, kv_slot, hk, p.kv_format, lane);
        o = o * alpha + vv * beta;
        l = l * alpha + beta;
        m = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_o[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float sink_val = float(q_proj_out[size_t(t) * p.in_stride + p.sink_col_offset + h]);
        float fm = sink_val;
        float fl = 1.0f;
        float4 fo = float4(0.0f);

        // Merge Cascade Phase 1 shared-prefix partial (if active for this user!)
        if (shared_keys > 0u) {
            const size_t pidx = size_t(b) * 24u + h;
            float pm = part_m[pidx];
            float pl = part_l[pidx];
            if (pl > 0.0f) {
                float m_new = max(fm, pm);
                float a0 = metal::exp(fm - m_new);
                float a1 = metal::exp(pm - m_new);
                fo = fo * a0 + part_o[pidx * 32u + lane] * a1;
                fl = fl * a0 + pl * a1;
                fm = m_new;
            }
        }

        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            float sl = sm_l[s];
            if (sl > 0.0f) {
                float sm = sm_m[s];
                float m_new = max(fm, sm);
                float a0 = metal::exp(fm - m_new);
                float a1 = metal::exp(sm - m_new);
                fo = fo * a0 + sm_o[s][lane] * a1;
                fl = fl * a0 + sl * a1;
                fm = m_new;
            }
        }
        fo *= (1.0f / fl);

        const device half4* g4 = reinterpret_cast<const device half4*>(
            q_proj_out + size_t(t) * p.in_stride + p.gate_col_offset + h * 128u);
        float4 gv = float4(g4[lane]);
        float4 gated = float4(
            fo.x * fast_sigmoid(gv.x),
            fo.y * fast_sigmoid(gv.y),
            fo.z * fast_sigmoid(gv.z),
            fo.w * fast_sigmoid(gv.w)
        );
        device half4* dst = reinterpret_cast<device half4*>(out_gated + size_t(t) * 3072u + h * 128u);
        dst[lane] = half4(gated);
    }
}

struct BatchedMoeSumParams {
    uint B;
    uint slot_stride_f32;
    uint state_off_f32;
    float conv_scale;
};

// Grid: (ceil(2304 / 256), B, 1), TG: (256, 1, 1)
kernel void inkling2_moe_sum_conv_resid_batched(
    const device half*  z_in      [[buffer(0)]], // [B, 8, 2304]
    const device float* weights   [[buffer(1)]], // [B, 8]
    const device float* mlp_conv  [[buffer(2)]], // [2304, 4]
    device float*       conv_pool [[buffer(3)]],
    const device uint*  seq_slots [[buffer(4)]], // [B]
    const device float* residual  [[buffer(5)]], // [B, 2304]
    device half*        h_out     [[buffer(6)]], // [B, 2304]
    constant BatchedMoeSumParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    constexpr uint H_DIM = 2304u;
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= H_DIM || b >= p.B) return;

    const uint slot = seq_slots[b];
    device float* state = conv_pool + size_t(slot) * p.slot_stride_f32 + p.state_off_f32;
    float s0 = state[0u * H_DIM + c];
    float s1 = state[1u * H_DIM + c];
    float s2 = state[2u * H_DIM + c];

    const device half*  zp = z_in + size_t(b) * 8u * H_DIM + c;
    const device float* wp = weights + size_t(b) * 8u;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        acc = fma(float(zp[k * H_DIM]), wp[k], acc);
    }
    float x = float(half(acc));
    const device float* cw = mlp_conv + size_t(c) * 4u;
    float conv = cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * x;
    float o = float(half((conv + x) * p.conv_scale));
    h_out[size_t(b) * H_DIM + c] = half(residual[size_t(b) * H_DIM + c] + o);

    state[0u * H_DIM + c] = s1;
    state[1u * H_DIM + c] = s2;
    state[2u * H_DIM + c] = x;
}

// Physical 32-token KV block Copy-on-Write kernel (for PagedKVCacheManager CoW forks!)
// Grid: (num_ops, 1, 1), TG: (256, 1, 1)
struct PagedCowParams {
    uint num_ops;
    uint block_u32_words; // (32 * 8 * head_bytes) / 4
};

kernel void inkling2_paged_cow_copy(
    device uint*       k_pool   [[buffer(0)]],
    device uint*       v_pool   [[buffer(1)]],
    const device int*  src_blks [[buffer(2)]],
    const device int*  dst_blks [[buffer(3)]],
    constant PagedCowParams& p  [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgp >= p.num_ops) return;
    const size_t sb = size_t(src_blks[tgp]) * p.block_u32_words;
    const size_t db = size_t(dst_blks[tgp]) * p.block_u32_words;
    for (uint i = tid; i < p.block_u32_words; i += 256u) {
        k_pool[db + i] = k_pool[sb + i];
        v_pool[db + i] = v_pool[sb + i];
    }
}


