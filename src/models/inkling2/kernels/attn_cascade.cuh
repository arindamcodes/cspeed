// src/models/inkling2/kernels/attn_cascade.cuh - Fused Shared-Prefix Cascade Tensor-Core Decode Attention
// (FlashInfer / Hydragen style) for paged KV caches across FP16, FP8, INT8, and NVFP4.
//
// Phase 1 (Prefix): Groups all concurrent batch segments' query heads into a single GEMM pass over the
//   longest common physical KV block prefix [0 .. shared_prefix_keys), reading and dequantizing each
//   shared KV block ONCE instead of once per segment. Uses FlashAttention-2 warp-split-M (BM=64,
//   register-direct QK -> online softmax -> P-pack -> PV) for M > 32, and split-N (BM=16/32) for small M.
// Phase 2 (Tail): Per-segment MMA pass over only each slot's short unique tail [shared_prefix_keys .. pos].
// Phase 3 (Combine): Reuses Basalt's existing fused attn_combine_kernel (LSE + sink + sigmoid gate + Q8_1).
#pragma once

#include "attn_common.cuh"

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::inkling2 {
namespace {

enum class CascadeKv { Fp16, Fp8, Int8, Nvfp4 };

template <CascadeKv KV>
__host__ __device__ constexpr int cascade_row_bytes() {
    if constexpr (KV == CascadeKv::Nvfp4) return kKvNvfp4RowBytes;
    else if constexpr (KV == CascadeKv::Fp8) return kHeadDim;
    else if constexpr (KV == CascadeKv::Int8) return kKvInt8RowBytes;
    else return kHeadDim * 2;
}

template <CascadeKv KV>
__host__ __device__ constexpr int cascade_elems_per_load() {
    if constexpr (KV == CascadeKv::Nvfp4) return 32;
    else if constexpr (KV == CascadeKv::Fp8 || KV == CascadeKv::Int8) return 16;
    else return 8;
}

// Fetch one 64-key chunk of K or V from paged KV cache into thread-local registers.
template <CascadeKv KV, int NI>
__device__ __forceinline__ void cascade_fetch_chunk(const uint8_t* __restrict__ base, const int32_t* __restrict__ bt,
                                                    int c0, int p_max, int tid,
                                                    uint4 (&pbuf)[NI], uint2 (&sc_raw)[NI], unsigned& pmask) {
    constexpr int HD = kHeadDim;
    constexpr int kElems = cascade_elems_per_load<KV>();
    constexpr int kRowBytes = cascade_row_bytes<KV>();
    constexpr int kGroupsPerRow = HD / kElems;
    pmask = 0u;
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int idx = tid + j * 128;
        const int cell = idx / kGroupsPerRow;
        const int grp = idx - cell * kGroupsPerRow;
        const int key = c0 + cell;
        if (key <= p_max) {
            const uint32_t rkey = ((uint32_t) bt[key >> kKvBlockShift] << kKvBlockShift) |
                                  ((uint32_t) key & kKvBlockMask);
            const size_t row_off = (size_t) rkey * kKvHeads * kRowBytes;
            if constexpr (KV == CascadeKv::Nvfp4) {
                pbuf[j] = *reinterpret_cast<const uint4*>(base + row_off + (size_t) grp * 16);
                if (grp == 0) sc_raw[j] = *reinterpret_cast<const uint2*>(base + row_off + HD / 2);
            } else if constexpr (KV == CascadeKv::Int8) {
                pbuf[j] = *reinterpret_cast<const uint4*>(base + row_off + (size_t) grp * 16);
                if (grp == 0) sc_raw[j].x = *reinterpret_cast<const uint32_t*>(base + row_off + HD);
            } else {
                const size_t off = row_off + (size_t) grp * 16;
                pbuf[j] = *reinterpret_cast<const uint4*>(base + off);
            }
            pmask |= 1u << j;
        } else {
            pbuf[j] = make_uint4(0, 0, 0, 0);
            if constexpr (KV == CascadeKv::Nvfp4 || KV == CascadeKv::Int8) sc_raw[j] = make_uint2(0, 0);
        }
    }
}

// Unpack fetched chunk registers into shared memory kvs[64][LD] (bank-conflict-free fp16).
template <CascadeKv KV, int NI, int LD>
__device__ __forceinline__ void cascade_commit_chunk(const uint4 (&pbuf)[NI], const uint2 (&sc_raw)[NI],
                                                     unsigned pmask, int tid, int lane, __half (&kvs)[64][LD]) {
    constexpr int HD = kHeadDim;
    constexpr int kElems = cascade_elems_per_load<KV>();
    constexpr int kGroupsPerRow = HD / kElems;
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int idx = tid + j * 128;
        const int cell = idx / kGroupsPerRow;
        const int grp = idx - cell * kGroupsPerRow;
        const int d0 = grp * kElems;
        if constexpr (KV == CascadeKv::Nvfp4) {
            const int base_lane = lane & ~3;
            const uint32_t sx = __shfl_sync(0xffffffffu, sc_raw[j].x, base_lane);
            const uint32_t sy = __shfl_sync(0xffffffffu, sc_raw[j].y, base_lane);
            const uint32_t sc2 = ((grp & 2) ? sy : sx) >> (16 * (grp & 1));
            uint4 w0 = make_uint4(0, 0, 0, 0), w1 = make_uint4(0, 0, 0, 0);
            uint4 w2 = make_uint4(0, 0, 0, 0), w3 = make_uint4(0, 0, 0, 0);
            if ((pmask >> j) & 1u) {
                unsigned s0_h2, s1_h2;
                nvfp4_sc2_h2(sc2, s0_h2, s1_h2);
                w0 = decode8_nvfp4_h2(pbuf[j].x, s0_h2);
                w1 = decode8_nvfp4_h2(pbuf[j].y, s0_h2);
                w2 = decode8_nvfp4_h2(pbuf[j].z, s1_h2);
                w3 = decode8_nvfp4_h2(pbuf[j].w, s1_h2);
            }
            *reinterpret_cast<uint4*>(&kvs[cell][d0]) = w0;
            *reinterpret_cast<uint4*>(&kvs[cell][d0 + 8]) = w1;
            *reinterpret_cast<uint4*>(&kvs[cell][d0 + 16]) = w2;
            *reinterpret_cast<uint4*>(&kvs[cell][d0 + 24]) = w3;
        } else if constexpr (KV == CascadeKv::Fp8) {
            uint4 w0 = make_uint4(0, 0, 0, 0), w1 = make_uint4(0, 0, 0, 0);
            if ((pmask >> j) & 1u) {
                w0 = fp8x8_to_f16x8(make_uint2(pbuf[j].x, pbuf[j].y));
                w1 = fp8x8_to_f16x8(make_uint2(pbuf[j].z, pbuf[j].w));
            }
            *reinterpret_cast<uint4*>(&kvs[cell][d0]) = w0;
            *reinterpret_cast<uint4*>(&kvs[cell][d0 + 8]) = w1;
        } else if constexpr (KV == CascadeKv::Int8) {
            const uint32_t sc_u = __shfl_sync(0xffffffffu, sc_raw[j].x, lane & ~7);
            uint4 w0 = make_uint4(0, 0, 0, 0), w1 = make_uint4(0, 0, 0, 0);
            if ((pmask >> j) & 1u) {
                const __half sc = __ushort_as_half((uint16_t) (sc_u >> (16 * (grp >> 2))));
                uint32_t h[8];
                unpack16_int8_h2<true>(pbuf[j], __half2half2(sc), h);
                w0 = make_uint4(h[0], h[1], h[2], h[3]);
                w1 = make_uint4(h[4], h[5], h[6], h[7]);
            }
            *reinterpret_cast<uint4*>(&kvs[cell][d0]) = w0;
            *reinterpret_cast<uint4*>(&kvs[cell][d0 + 8]) = w1;
        } else {
            const uint4 w = ((pmask >> j) & 1u) ? pbuf[j] : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&kvs[cell][d0]) = w;
        }
    }
}

// ====================================================================================================================
// Phase 1A: FlashAttention-2 Warp-Split-M Cascade Prefix Kernel (BM=64, 4 warps = 128 threads).
// Each warp owns 16 query rows across ALL concurrent segments, computes QK -> online softmax -> P-pack -> PV
// 100% in registers with zero smem for S/P/rs (only 34.8 KiB total smem -> high SM occupancy).
// ====================================================================================================================
template <CascadeKv KV>
__global__ void __launch_bounds__(128, 2)
attn_cascade_prefix_fa2_kernel(AttnArgs a, int total_rows, int prefix_splits, int z_stride,
                               float* __restrict__ part_ml, float* __restrict__ part_acc) {
    constexpr int BM = 64;
    constexpr int HD = kHeadDim;
    constexpr int CHUNK = 64;
    constexpr int LD = HD + 8;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr int kElems = cascade_elems_per_load<KV>();
    constexpr int NI = CHUNK * HD / kElems / 128;
    constexpr int kRowBytes = cascade_row_bytes<KV>();

    __shared__ __align__(16) __half qs[BM][LD];
    __shared__ __align__(16) __half kvs[CHUNK][LD];
    __shared__ int rpos[BM];

    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = (int) blockIdx.y, s = (int) blockIdx.z;
    const int M = total_rows * kGroup;
    const int m0 = (int) blockIdx.x * BM;
    if (m0 >= M) return;

    if (tid < BM) {
        const int m = m0 + tid;
        rpos[tid] = (m < M) ? a.pos[m / kGroup] : -1;
    }
    const float qscale = a.scale * kLog2e;
    for (int idx = tid; idx < BM * HD; idx += 128) {
        const int i = idx / HD, d = idx - i * HD, m = m0 + i;
        const float v = (m < M) ? a.q[((size_t) (m / kGroup) * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * HD + d] * qscale : 0.0f;
        qs[i][d] = __float2half_rn(v);
    }
    __syncthreads();

    const int prefix_chunks = a.shared_prefix_keys >> 6;
    const int p_max_prefix = a.shared_prefix_keys - 1;
    const uint8_t* kbase = static_cast<const uint8_t*>(seg_cache(a.seg, 0).k) + (size_t) kvh * kRowBytes;
    const uint8_t* vbase = static_cast<const uint8_t*>(seg_cache(a.seg, 0).v) + (size_t) kvh * kRowBytes;
    const int32_t* bt = seg_cache(a.seg, 0).block_table;

    const int i_lo = warp * 16 + g, i_hi = i_lo + 8;
    const int m_lo = m0 + i_lo, m_hi = m0 + i_hi;
    const int p_lo = rpos[i_lo], p_hi = rpos[i_hi];
    const float* rptr_lo = (m_lo < M) ? (a.r + ((size_t) (m_lo / kGroup) * kHeads + (size_t) kvh * kGroup + (m_lo % kGroup)) * kRel) : nullptr;
    const float* rptr_hi = (m_hi < M) ? (a.r + ((size_t) (m_hi / kGroup) * kHeads + (size_t) kvh * kGroup + (m_hi % kGroup)) * kRel) : nullptr;

    float rm_lo = -INFINITY, rm_hi = -INFINITY;
    float rl_lo = 0.0f, rl_hi = 0.0f;
    float acc[HD / 8][4];
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

    uint4 pbuf[NI];
    uint2 sc_raw[NI];
    unsigned pmask = 0u;

    if (s < prefix_chunks) {
        cascade_fetch_chunk<KV, NI>(kbase, bt, s * CHUNK, p_max_prefix, tid, pbuf, sc_raw, pmask);
    }

    for (int chunk = s; chunk < prefix_chunks; chunk += prefix_splits) {
        const int c0 = chunk * CHUNK;
        // 1. Commit K into kvs[64][LD]
        cascade_commit_chunk<KV, NI, LD>(pbuf, sc_raw, pmask, tid, lane, kvs);
        __syncthreads();

        // 2. Start fetching V for this chunk while computing QK Tensor-Core GEMM
        cascade_fetch_chunk<KV, NI>(vbase, bt, c0, p_max_prefix, tid, pbuf, sc_raw, pmask);

        // 3. QK GEMM: [16, 128] x [64, 128]^T -> s_reg[8][4] in registers (Q reused 8x!)
        float s_reg[8][4];
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) s_reg[nc][0] = s_reg[nc][1] = s_reg[nc][2] = s_reg[nc][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < HD; k += 16) {
            unsigned a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &qs[warp * 16 + (lane & 15)][k + (lane >> 4) * 8]);
#pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                unsigned b0, b1;
                ldsm_x2(b0, b1, &kvs[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                mma16816(s_reg[nc], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // 4. Commit V into kvs[64][LD] and prefetch next chunk's K
        cascade_commit_chunk<KV, NI, LD>(pbuf, sc_raw, pmask, tid, lane, kvs);
        if (chunk + prefix_splits < prefix_chunks) {
            cascade_fetch_chunk<KV, NI>(kbase, bt, (chunk + prefix_splits) * CHUNK, p_max_prefix, tid, pbuf, sc_raw, pmask);
        }

        // 5. In-register online softmax + optional rel_bias + direct P-fragment packing (zero smem!)
        const bool rel_lo = p_lo >= 0 && (p_lo - c0) < (kExtent + CHUNK);
        const bool rel_hi = p_hi >= 0 && (p_hi - c0) < (kExtent + CHUNK);
        float mx_lo = -INFINITY, mx_hi = -INFINITY;
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int k0 = c0 + nc * 8 + 2 * c;
            const int k1 = k0 + 1;
            if (p_lo < 0 || k0 > p_lo) s_reg[nc][0] = -INFINITY;
            else if (rel_lo) {
                const int dist = p_lo - k0;
                if (dist < kExtent) {
                    float b = 0.0f;
#pragma unroll
                    for (int ri = 0; ri < kRel; ++ri)
                        b = fmaf(__fmul_rn(__ldg(rptr_lo + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                    s_reg[nc][0] += b;
                }
            }
            if (p_lo < 0 || k1 > p_lo) s_reg[nc][1] = -INFINITY;
            else if (rel_lo) {
                const int dist = p_lo - k1;
                if (dist < kExtent) {
                    float b = 0.0f;
#pragma unroll
                    for (int ri = 0; ri < kRel; ++ri)
                        b = fmaf(__fmul_rn(__ldg(rptr_lo + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                    s_reg[nc][1] += b;
                }
            }
            mx_lo = fmaxf(mx_lo, fmaxf(s_reg[nc][0], s_reg[nc][1]));

            if (p_hi < 0 || k0 > p_hi) s_reg[nc][2] = -INFINITY;
            else if (rel_hi) {
                const int dist = p_hi - k0;
                if (dist < kExtent) {
                    float b = 0.0f;
#pragma unroll
                    for (int ri = 0; ri < kRel; ++ri)
                        b = fmaf(__fmul_rn(__ldg(rptr_hi + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                    s_reg[nc][2] += b;
                }
            }
            if (p_hi < 0 || k1 > p_hi) s_reg[nc][3] = -INFINITY;
            else if (rel_hi) {
                const int dist = p_hi - k1;
                if (dist < kExtent) {
                    float b = 0.0f;
#pragma unroll
                    for (int ri = 0; ri < kRel; ++ri)
                        b = fmaf(__fmul_rn(__ldg(rptr_hi + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                    s_reg[nc][3] += b;
                }
            }
            mx_hi = fmaxf(mx_hi, fmaxf(s_reg[nc][2], s_reg[nc][3]));
        }
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));

        const float mnew_lo = fmaxf(rm_lo, mx_lo);
        const float mnew_hi = fmaxf(rm_hi, mx_hi);
        const float a_lo = (mx_lo == -INFINITY) ? 1.0f : (rm_lo == -INFINITY ? 0.0f : exp2f(rm_lo - mnew_lo));
        const float a_hi = (mx_hi == -INFINITY) ? 1.0f : (rm_hi == -INFINITY ? 0.0f : exp2f(rm_hi - mnew_hi));

        float l_lo = 0.0f, l_hi = 0.0f;
        uint32_t p_reg[4][4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const float p00 = (s_reg[2 * ks][0] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks][0] - mnew_lo);
            const float p01 = (s_reg[2 * ks][1] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks][1] - mnew_lo);
            const float p10 = (s_reg[2 * ks][2] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks][2] - mnew_hi);
            const float p11 = (s_reg[2 * ks][3] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks][3] - mnew_hi);
            const float p20 = (s_reg[2 * ks + 1][0] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks + 1][0] - mnew_lo);
            const float p21 = (s_reg[2 * ks + 1][1] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks + 1][1] - mnew_lo);
            const float p30 = (s_reg[2 * ks + 1][2] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks + 1][2] - mnew_hi);
            const float p31 = (s_reg[2 * ks + 1][3] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks + 1][3] - mnew_hi);
            l_lo += p00 + p01 + p20 + p21;
            l_hi += p10 + p11 + p30 + p31;
            const __half2 h0 = __floats2half2_rn(p00, p01);
            const __half2 h1 = __floats2half2_rn(p10, p11);
            const __half2 h2 = __floats2half2_rn(p20, p21);
            const __half2 h3 = __floats2half2_rn(p30, p31);
            p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
            p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
            p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
            p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
        }
        l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 1);
        l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 2);
        l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 1);
        l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 2);
        if (mx_lo > -INFINITY) {
            rl_lo = fmaf(rl_lo, a_lo, l_lo);
            rm_lo = mnew_lo;
        }
        if (mx_hi > -INFINITY) {
            rl_hi = fmaf(rl_hi, a_hi, l_hi);
            rm_hi = mnew_hi;
        }
#pragma unroll
        for (int n = 0; n < HD / 8; ++n) {
            acc[n][0] *= a_lo;
            acc[n][1] *= a_lo;
            acc[n][2] *= a_hi;
            acc[n][3] *= a_hi;
        }
        __syncthreads();

        // 6. PV GEMM: [16, 64] x [64, 128] -> acc[16][4]
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kk = ks * 16;
#pragma unroll
            for (int n = 0; n < HD / 8; ++n) {
                unsigned b0, b1;
                ldsm_x2_t(b0, b1, &kvs[kk + (lane & 15)][n * 8]);
                mma16816(acc[n], p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1);
            }
        }
        __syncthreads();
    }

    // Epilogue: store partials for rows i_lo and i_hi into split s
    const auto store_row = [&](int m, float rm_v, float rl_v, int hr) {
        if (m >= M) return;
        const int r = m / kGroup, hg = m % kGroup;
        const size_t slot = ((size_t) r * kHeads + (size_t) kvh * kGroup + hg) * z_stride + s;
        if (c == 0) {
            part_ml[slot * 2] = (rm_v == -INFINITY) ? -INFINITY : rm_v * kLn2;
            part_ml[slot * 2 + 1] = rl_v;
        }
#pragma unroll
        for (int n = 0; n < HD / 8; ++n) {
            const int d = n * 8 + 2 * c;
            part_acc[slot * HD + d] = (rm_v == -INFINITY) ? 0.0f : acc[n][2 * hr];
            part_acc[slot * HD + d + 1] = (rm_v == -INFINITY) ? 0.0f : acc[n][2 * hr + 1];
        }
    };
    store_row(m_lo, rm_lo, rl_lo, 0);
    store_row(m_hi, rm_hi, rl_hi, 1);
}

// ====================================================================================================================
// Phase 1B (Small M <= 32) AND Phase 2 (Per-Segment Tail): Split-N 4-warp MMA Kernel (BM = 16 or 32).
// When IS_TAIL == false: flattens ALL segments over shared prefix [0 .. shared_prefix_keys) using seg.c[0].
// When IS_TAIL == true:  runs per-segment over unique tail [shared_prefix_keys .. pos[r]] writing to split
//                        index (prefix_splits + s). Always writes valid {-INFINITY, 0} on empty splits.
// ====================================================================================================================
template <CascadeKv KV, int BM, bool IS_TAIL>
__global__ void __launch_bounds__(128, BM == 16 ? 3 : 2)
attn_cascade_splitn_kernel(AttnArgs a, int total_rows, int tiles_per_seg, int prefix_splits, int n_splits, int z_stride,
                           float* __restrict__ part_ml, float* __restrict__ part_acc) {
    constexpr int HD = kHeadDim;
    constexpr int CHUNK = 64;
    constexpr int LD = HD + 8;
    constexpr int NT = HD / 32;
    constexpr int MT = BM / 16;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr int kElems = cascade_elems_per_load<KV>();
    constexpr int NI = CHUNK * HD / kElems / 128;
    constexpr int kRowBytes = cascade_row_bytes<KV>();

    union alignas(16) ScoreRow {
        float s[CHUNK + 1];
        __half p[CHUNK + 8];
    };
    __shared__ __align__(16) __half qs[BM][LD];
    __shared__ __align__(16) __half kvs[CHUNK][LD];
    __shared__ ScoreRow sp[BM];
    __shared__ float rm[BM], rl[BM], ra[BM];
    __shared__ int rpos[BM];

    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = (int) blockIdx.y, s = (int) blockIdx.z;

    int row0 = 0, rows = total_rows, m0 = 0;
    const void* k_ptr = seg_cache(a.seg, 0).k;
    const void* v_ptr = seg_cache(a.seg, 0).v;
    const int32_t* bt = seg_cache(a.seg, 0).block_table;
    if constexpr (IS_TAIL) {
        const bk::WindowSegs& at = seg_table(a.seg);
        const int seg = (int) blockIdx.x / tiles_per_seg;
        const int tile = (int) blockIdx.x % tiles_per_seg;
        if (seg >= at.n) return;
        row0 = at.row0[seg];
        rows = at.row0[seg + 1] - row0;
        m0 = tile * BM;
        k_ptr = seg_cache(a.seg, seg).k;
        v_ptr = seg_cache(a.seg, seg).v;
        bt = seg_cache(a.seg, seg).block_table;
    } else {
        m0 = (int) blockIdx.x * BM;
    }
    const int M = rows * kGroup;
    if (m0 >= M) return;

    if (tid < BM) {
        const int m = m0 + tid;
        rpos[tid] = (m < M) ? a.pos[row0 + m / kGroup] : -1;
        rm[tid] = -INFINITY;
        rl[tid] = 0.0f;
    }
    __syncthreads();

    int p_max = -1;
#pragma unroll
    for (int i = 0; i < BM; ++i) p_max = max(p_max, rpos[i]);
    if (p_max < 0) return;

    const int start_chunk = IS_TAIL ? (a.shared_prefix_keys >> 6) : 0;
    const int end_chunk = IS_TAIL ? ((p_max + 1 + CHUNK - 1) / CHUNK) : (a.shared_prefix_keys >> 6);
    const int first_chunk = start_chunk + s;
    const int eff_p_max = IS_TAIL ? p_max : min(p_max, a.shared_prefix_keys - 1);

    float acc[MT][NT][4];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[t][n][0] = acc[t][n][1] = acc[t][n][2] = acc[t][n][3] = 0.0f;

    if (first_chunk < end_chunk) {
        const float qscale = a.scale * kLog2e;
        for (int idx = tid; idx < BM * HD; idx += 128) {
            const int i = idx / HD, d = idx - i * HD, m = m0 + i;
            const float v = (m < M) ? a.q[((size_t) (row0 + m / kGroup) * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * HD + d] * qscale : 0.0f;
            qs[i][d] = __float2half_rn(v);
        }

        const uint8_t* kbase = static_cast<const uint8_t*>(k_ptr) + (size_t) kvh * kRowBytes;
        const uint8_t* vbase = static_cast<const uint8_t*>(v_ptr) + (size_t) kvh * kRowBytes;

        uint4 pbuf[NI];
        uint2 sc_raw[NI];
        unsigned pmask = 0u;
        cascade_fetch_chunk<KV, NI>(kbase, bt, first_chunk * CHUNK, eff_p_max, tid, pbuf, sc_raw, pmask);
        __syncthreads();

        for (int chunk = first_chunk; chunk < end_chunk; chunk += n_splits) {
            const int c0 = chunk * CHUNK;
            cascade_commit_chunk<KV, NI, LD>(pbuf, sc_raw, pmask, tid, lane, kvs);
            __syncthreads();

            cascade_fetch_chunk<KV, NI>(vbase, bt, c0, eff_p_max, tid, pbuf, sc_raw, pmask);

            for (int nc = warp; nc < CHUNK / 8; nc += 4) {
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int k = 0; k < HD; k += 16) {
                        unsigned a0, a1, a2, a3, b0, b1;
                        ldsm_x4(a0, a1, a2, a3, &qs[t * 16 + (lane & 15)][k + (lane >> 4) * 8]);
                        ldsm_x2(b0, b1, &kvs[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                        mma16816(s4, a0, a1, a2, a3, b0, b1);
                    }
                    sp[t * 16 + g].s[nc * 8 + 2 * c] = s4[0];
                    sp[t * 16 + g].s[nc * 8 + 2 * c + 1] = s4[1];
                    sp[t * 16 + g + 8].s[nc * 8 + 2 * c] = s4[2];
                    sp[t * 16 + g + 8].s[nc * 8 + 2 * c + 1] = s4[3];
                }
            }
            __syncthreads();

            cascade_commit_chunk<KV, NI, LD>(pbuf, sc_raw, pmask, tid, lane, kvs);
            if (chunk + n_splits < end_chunk) {
                cascade_fetch_chunk<KV, NI>(kbase, bt, (chunk + n_splits) * CHUNK, eff_p_max, tid, pbuf, sc_raw, pmask);
            }

            for (int i = warp; i < BM; i += 4) {
                const int p = rpos[i];
                const int m = m0 + i;
                const bool maybe_rel = p >= 0 && (p - c0) < (kExtent + CHUNK);
                const float* rptr = (maybe_rel && m < M)
                                        ? (a.r + ((size_t) (row0 + m / kGroup) * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * kRel)
                                        : nullptr;
                float pv_row[CHUNK / 32], mx = -INFINITY;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const int cc = lane + 32 * u;
                    const int key = c0 + cc;
                    float val = -INFINITY;
                    if (p >= 0 && key <= p && (IS_TAIL || key < a.shared_prefix_keys)) {
                        val = sp[i].s[cc];
                        if (maybe_rel) {
                            const int dist = p - key;
                            if (dist < kExtent) {
                                float b = 0.0f;
#pragma unroll
                                for (int ri = 0; ri < kRel; ++ri)
                                    b = fmaf(__fmul_rn(__ldg(rptr + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                                val += b;
                            }
                        }
                    }
                    pv_row[u] = val;
                    mx = fmaxf(mx, val);
                }
                mx = warp_max(mx);
                const float mold = rm[i], mnew = fmaxf(mold, mx);
                float l = 0.0f;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const float pr = (pv_row[u] == -INFINITY) ? 0.0f : exp2f(pv_row[u] - mnew);
                    sp[i].p[lane + 32 * u] = __float2half_rn(pr);
                    l += pr;
                }
                l = warp_sum(l);
                if (lane == 0) {
                    const float alpha = (mx == -INFINITY) ? 1.0f : (mold == -INFINITY ? 0.0f : exp2f(mold - mnew));
                    ra[i] = alpha;
                    if (mx > -INFINITY) {
                        rl[i] = fmaf(rl[i], alpha, l);
                        rm[i] = mnew;
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const float ag = ra[t * 16 + g], ag8 = ra[t * 16 + g + 8];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    acc[t][n][0] *= ag;
                    acc[t][n][1] *= ag;
                    acc[t][n][2] *= ag8;
                    acc[t][n][3] *= ag8;
                }
            }
#pragma unroll
            for (int kk = 0; kk < CHUNK; kk += 16) {
                unsigned b0[NT], b1[NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) ldsm_x2_t(b0[n], b1[n], &kvs[kk + (lane & 15)][warp * (HD / 4) + n * 8]);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    unsigned a0, a1, a2, a3;
                    ldsm_x4(a0, a1, a2, a3, &sp[t * 16 + (lane & 15)].p[kk + (lane >> 4) * 8]);
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma16816(acc[t][n], a0, a1, a2, a3, b0[n], b1[n]);
                }
            }
            __syncthreads();
        }
    }

    const int out_s = IS_TAIL ? (prefix_splits + s) : s;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int i = t * 16 + g + 8 * hr, m = m0 + i;
            if (m >= M) continue;
            const int r = row0 + m / kGroup, hg = m % kGroup;
            const size_t slot = ((size_t) r * kHeads + (size_t) kvh * kGroup + hg) * z_stride + out_s;
            if (warp == 0 && c == 0) {
                part_ml[slot * 2] = (rm[i] == -INFINITY) ? -INFINITY : rm[i] * kLn2;
                part_ml[slot * 2 + 1] = rl[i];
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int d = warp * (HD / 4) + n * 8 + 2 * c;
                part_acc[slot * HD + d] = (rm[i] == -INFINITY) ? 0.0f : acc[t][n][2 * hr];
                part_acc[slot * HD + d + 1] = (rm[i] == -INFINITY) ? 0.0f : acc[t][n][2 * hr + 1];
            }
        }
    }
}

template <CascadeKv KV>
void launch_cascade_typed(const AttnArgs& a, int rows, int nseg, int max_seg_rows, int prefix_splits, int tail_splits,
                          int z_stride, float* part_ml, float* part_acc, cudaStream_t s) {
    const int total_m = rows * kGroup;
    if (total_m > 32) {
        const int n_tiles = (total_m + 63) / 64;
        const dim3 pgrid((unsigned) n_tiles, kKvHeads, (unsigned) prefix_splits);
        bk::launch_pdl(attn_cascade_prefix_fa2_kernel<KV>, pgrid, dim3(128), 0, s, a, rows, prefix_splits, z_stride,
                       part_ml, part_acc);
    } else if (total_m > 16) {
        const dim3 pgrid(1u, kKvHeads, (unsigned) prefix_splits);
        bk::launch_pdl(attn_cascade_splitn_kernel<KV, 32, false>, pgrid, dim3(128), 0, s, a, rows, 1, prefix_splits,
                       prefix_splits, z_stride, part_ml, part_acc);
    } else {
        const dim3 pgrid(1u, kKvHeads, (unsigned) prefix_splits);
        bk::launch_pdl(attn_cascade_splitn_kernel<KV, 16, false>, pgrid, dim3(128), 0, s, a, rows, 1, prefix_splits,
                       prefix_splits, z_stride, part_ml, part_acc);
    }
    const int tail_bm = max_seg_rows * kGroup > 16 ? 32 : 16;
    const int tiles_per_seg = (max_seg_rows * kGroup + tail_bm - 1) / tail_bm;
    const dim3 tgrid((unsigned) (nseg * tiles_per_seg), kKvHeads, (unsigned) tail_splits);
    if (tail_bm == 32) {
        bk::launch_pdl(attn_cascade_splitn_kernel<KV, 32, true>, tgrid, dim3(128), 0, s, a, rows, tiles_per_seg,
                       prefix_splits, tail_splits, z_stride, part_ml, part_acc);
    } else {
        bk::launch_pdl(attn_cascade_splitn_kernel<KV, 16, true>, tgrid, dim3(128), 0, s, a, rows, tiles_per_seg,
                       prefix_splits, tail_splits, z_stride, part_ml, part_acc);
    }
}


// ====================================================================================================================
// Multi-Family Cascade Prefix Kernel (FlashAttention-2 Warp-Split-M, BM=64):
// Runs ONE kernel launch across up to kMaxCascadeGroups distinct shared-prefix families inside the same batch,
// reading each family's shared physical KV prefix ONCE via seg_cache(a.seg, grp.ref_seg).
// ====================================================================================================================
template <CascadeKv KV>
__global__ void __launch_bounds__(128, 2)
attn_cascade_prefix_multi_fa2_kernel(AttnArgs a, int prefix_splits, int z_stride,
                                     float* __restrict__ part_ml, float* __restrict__ part_acc) {
    constexpr int BM = 64;
    constexpr int HD = kHeadDim;
    constexpr int CHUNK = 64;
    constexpr int LD = HD + 8;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr int kElems = cascade_elems_per_load<KV>();
    constexpr int NI = CHUNK * HD / kElems / 128;
    constexpr int kRowBytes = cascade_row_bytes<KV>();

    __shared__ __align__(16) __half qs[BM][LD];
    __shared__ __align__(16) __half kvs[CHUNK][LD];
    __shared__ int rpos[BM];
    __shared__ int ridx[BM];

    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const CascadePlan& plan = *a.cascade_plan_d;
    const int tile_idx = (int) blockIdx.x;
    if (tile_idx >= plan.total_tiles) return;
    const CascadeTileDesc td = plan.tiles[tile_idx];
    const CascadeGroup grp = plan.groups[td.group_id];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = (int) blockIdx.y, s = (int) blockIdx.z;
    const int M = grp.n_rows * kGroup;
    const int m0 = (int) td.tile_in_group * BM;
    if (m0 >= M) return;

    if (tid < BM) {
        const int m = m0 + tid;
        if (m < M) {
            const int r = (int) plan.row_ids[grp.row_off + m / kGroup];
            ridx[tid] = r;
            rpos[tid] = a.pos[r];
        } else {
            ridx[tid] = -1;
            rpos[tid] = -1;
        }
    }
    __syncthreads();

    const float qscale = a.scale * kLog2e;
    for (int idx = tid; idx < BM * HD; idx += 128) {
        const int i = idx / HD, d = idx - i * HD, m = m0 + i;
        const int r = ridx[i];
        const float v = (r >= 0) ? a.q[((size_t) r * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * HD + d] * qscale : 0.0f;
        qs[i][d] = __float2half_rn(v);
    }
    __syncthreads();

    const int prefix_chunks = grp.shared_prefix_keys >> 6;
    const int p_max_prefix = grp.shared_prefix_keys - 1;
    const SegCaches& sc = seg_cache(a.seg, grp.ref_seg);
    const uint8_t* kbase = static_cast<const uint8_t*>(sc.k) + (size_t) kvh * kRowBytes;
    const uint8_t* vbase = static_cast<const uint8_t*>(sc.v) + (size_t) kvh * kRowBytes;
    const int32_t* bt = sc.block_table;

    const int i_lo = warp * 16 + g, i_hi = i_lo + 8;
    const int m_lo = m0 + i_lo, m_hi = m0 + i_hi;
    const int r_lo = ridx[i_lo], r_hi = ridx[i_hi];
    const int p_lo = rpos[i_lo], p_hi = rpos[i_hi];
    const float* rptr_lo = (r_lo >= 0) ? (a.r + ((size_t) r_lo * kHeads + (size_t) kvh * kGroup + (m_lo % kGroup)) * kRel) : nullptr;
    const float* rptr_hi = (r_hi >= 0) ? (a.r + ((size_t) r_hi * kHeads + (size_t) kvh * kGroup + (m_hi % kGroup)) * kRel) : nullptr;

    float rm_lo = -INFINITY, rm_hi = -INFINITY;
    float rl_lo = 0.0f, rl_hi = 0.0f;
    float acc[HD / 8][4];
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

    uint4 pbuf[NI];
    uint2 sc_raw[NI];
    unsigned pmask = 0u;

    if (s < prefix_chunks) {
        cascade_fetch_chunk<KV, NI>(kbase, bt, s * CHUNK, p_max_prefix, tid, pbuf, sc_raw, pmask);
    }

    for (int chunk = s; chunk < prefix_chunks; chunk += prefix_splits) {
        const int c0 = chunk * CHUNK;
        cascade_commit_chunk<KV, NI, LD>(pbuf, sc_raw, pmask, tid, lane, kvs);
        __syncthreads();

        cascade_fetch_chunk<KV, NI>(vbase, bt, c0, p_max_prefix, tid, pbuf, sc_raw, pmask);

        float s_reg[8][4];
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) s_reg[nc][0] = s_reg[nc][1] = s_reg[nc][2] = s_reg[nc][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < HD; k += 16) {
            unsigned a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &qs[warp * 16 + (lane & 15)][k + (lane >> 4) * 8]);
#pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                unsigned b0, b1;
                ldsm_x2(b0, b1, &kvs[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                mma16816(s_reg[nc], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        cascade_commit_chunk<KV, NI, LD>(pbuf, sc_raw, pmask, tid, lane, kvs);
        if (chunk + prefix_splits < prefix_chunks) {
            cascade_fetch_chunk<KV, NI>(kbase, bt, (chunk + prefix_splits) * CHUNK, p_max_prefix, tid, pbuf, sc_raw, pmask);
        }

        const bool rel_lo = p_lo >= 0 && (p_lo - c0) < (kExtent + CHUNK);
        const bool rel_hi = p_hi >= 0 && (p_hi - c0) < (kExtent + CHUNK);
        float mx_lo = -INFINITY, mx_hi = -INFINITY;
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int k0 = c0 + nc * 8 + 2 * c;
            const int k1 = k0 + 1;
            if (p_lo < 0 || k0 > p_lo) s_reg[nc][0] = -INFINITY;
            else if (rel_lo) {
                const int dist = p_lo - k0;
                if (dist < kExtent) {
                    float b = 0.0f;
#pragma unroll
                    for (int ri = 0; ri < kRel; ++ri)
                        b = fmaf(__fmul_rn(__ldg(rptr_lo + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                    s_reg[nc][0] += b;
                }
            }
            if (p_lo < 0 || k1 > p_lo) s_reg[nc][1] = -INFINITY;
            else if (rel_lo) {
                const int dist = p_lo - k1;
                if (dist < kExtent) {
                    float b = 0.0f;
#pragma unroll
                    for (int ri = 0; ri < kRel; ++ri)
                        b = fmaf(__fmul_rn(__ldg(rptr_lo + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                    s_reg[nc][1] += b;
                }
            }
            mx_lo = fmaxf(mx_lo, fmaxf(s_reg[nc][0], s_reg[nc][1]));

            if (p_hi < 0 || k0 > p_hi) s_reg[nc][2] = -INFINITY;
            else if (rel_hi) {
                const int dist = p_hi - k0;
                if (dist < kExtent) {
                    float b = 0.0f;
#pragma unroll
                    for (int ri = 0; ri < kRel; ++ri)
                        b = fmaf(__fmul_rn(__ldg(rptr_hi + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                    s_reg[nc][2] += b;
                }
            }
            if (p_hi < 0 || k1 > p_hi) s_reg[nc][3] = -INFINITY;
            else if (rel_hi) {
                const int dist = p_hi - k1;
                if (dist < kExtent) {
                    float b = 0.0f;
#pragma unroll
                    for (int ri = 0; ri < kRel; ++ri)
                        b = fmaf(__fmul_rn(__ldg(rptr_hi + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                    s_reg[nc][3] += b;
                }
            }
            mx_hi = fmaxf(mx_hi, fmaxf(s_reg[nc][2], s_reg[nc][3]));
        }
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));

        const float mnew_lo = fmaxf(rm_lo, mx_lo);
        const float mnew_hi = fmaxf(rm_hi, mx_hi);
        const float a_lo = (mx_lo == -INFINITY) ? 1.0f : (rm_lo == -INFINITY ? 0.0f : exp2f(rm_lo - mnew_lo));
        const float a_hi = (mx_hi == -INFINITY) ? 1.0f : (rm_hi == -INFINITY ? 0.0f : exp2f(rm_hi - mnew_hi));

        float l_lo = 0.0f, l_hi = 0.0f;
        uint32_t p_reg[4][4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const float p00 = (s_reg[2 * ks][0] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks][0] - mnew_lo);
            const float p01 = (s_reg[2 * ks][1] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks][1] - mnew_lo);
            const float p10 = (s_reg[2 * ks][2] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks][2] - mnew_hi);
            const float p11 = (s_reg[2 * ks][3] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks][3] - mnew_hi);
            const float p20 = (s_reg[2 * ks + 1][0] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks + 1][0] - mnew_lo);
            const float p21 = (s_reg[2 * ks + 1][1] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks + 1][1] - mnew_lo);
            const float p30 = (s_reg[2 * ks + 1][2] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks + 1][2] - mnew_hi);
            const float p31 = (s_reg[2 * ks + 1][3] == -INFINITY) ? 0.0f : exp2f(s_reg[2 * ks + 1][3] - mnew_hi);
            l_lo += p00 + p01 + p20 + p21;
            l_hi += p10 + p11 + p30 + p31;
            const __half2 h0 = __floats2half2_rn(p00, p01);
            const __half2 h1 = __floats2half2_rn(p10, p11);
            const __half2 h2 = __floats2half2_rn(p20, p21);
            const __half2 h3 = __floats2half2_rn(p30, p31);
            p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
            p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
            p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
            p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
        }
        l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 1);
        l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 2);
        l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 1);
        l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 2);
        if (mx_lo > -INFINITY) {
            rl_lo = fmaf(rl_lo, a_lo, l_lo);
            rm_lo = mnew_lo;
        }
        if (mx_hi > -INFINITY) {
            rl_hi = fmaf(rl_hi, a_hi, l_hi);
            rm_hi = mnew_hi;
        }
#pragma unroll
        for (int n = 0; n < HD / 8; ++n) {
            acc[n][0] *= a_lo;
            acc[n][1] *= a_lo;
            acc[n][2] *= a_hi;
            acc[n][3] *= a_hi;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kk = ks * 16;
#pragma unroll
            for (int n = 0; n < HD / 8; ++n) {
                unsigned b0, b1;
                ldsm_x2_t(b0, b1, &kvs[kk + (lane & 15)][n * 8]);
                mma16816(acc[n], p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], b0, b1);
            }
        }
        __syncthreads();
    }

    const auto store_row = [&](int r, int m, float rm_v, float rl_v, int hr) {
        if (r < 0) return;
        const int hg = m % kGroup;
        const size_t slot = ((size_t) r * kHeads + (size_t) kvh * kGroup + hg) * z_stride + s;
        if (c == 0) {
            part_ml[slot * 2] = (rm_v == -INFINITY) ? -INFINITY : rm_v * kLn2;
            part_ml[slot * 2 + 1] = rl_v;
        }
#pragma unroll
        for (int n = 0; n < HD / 8; ++n) {
            const int d = n * 8 + 2 * c;
            part_acc[slot * HD + d] = (rm_v == -INFINITY) ? 0.0f : acc[n][2 * hr];
            part_acc[slot * HD + d + 1] = (rm_v == -INFINITY) ? 0.0f : acc[n][2 * hr + 1];
        }
    };
    store_row(r_lo, m_lo, rm_lo, rl_lo, 0);
    store_row(r_hi, m_hi, rm_hi, rl_hi, 1);
}

// Multi-family tail + independent-segment kernel:
// - Grouped segment (seg_spk > 0): runs s in [0 .. tail_splits), scanning [seg_spk .. pos] -> writes slot (prefix_splits + s).
// - Independent segment (seg_spk == 0): runs s in [0 .. prefix_splits + tail_splits), scanning [0 .. pos] -> writes slot s.
template <CascadeKv KV, int BM>
__global__ void __launch_bounds__(128, BM == 16 ? 3 : 2)
attn_cascade_tail_multi_kernel(AttnArgs a, int tiles_per_seg, int prefix_splits, int tail_splits, int z_stride,
                               float* __restrict__ part_ml, float* __restrict__ part_acc) {
    constexpr int HD = kHeadDim;
    constexpr int CHUNK = 64;
    constexpr int LD = HD + 8;
    constexpr int NT = HD / 32;
    constexpr int MT = BM / 16;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr int kElems = cascade_elems_per_load<KV>();
    constexpr int NI = CHUNK * HD / kElems / 128;
    constexpr int kRowBytes = cascade_row_bytes<KV>();

    union alignas(16) ScoreRow {
        float s[CHUNK + 1];
        __half p[CHUNK + 8];
    };
    __shared__ __align__(16) __half qs[BM][LD];
    __shared__ __align__(16) __half kvs[CHUNK][LD];
    __shared__ ScoreRow sp[BM];
    __shared__ float rm[BM], rl[BM], ra[BM];
    __shared__ int rpos[BM];

    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = (int) blockIdx.y, s = (int) blockIdx.z;
    const bk::WindowSegs& at = seg_table(a.seg);
    const int seg = (int) blockIdx.x / tiles_per_seg;
    const int tile = (int) blockIdx.x % tiles_per_seg;
    if (seg >= at.n) return;

    const int seg_spk = a.cascade_plan_d->seg_prefix_keys[seg];
    const bool is_indep = (seg_spk == 0);
    if (!is_indep && s >= tail_splits) return;

    const int row0 = at.row0[seg];
    const int rows = at.row0[seg + 1] - row0;
    const int M = rows * kGroup;
    const int m0 = tile * BM;
    if (m0 >= M) return;

    if (tid < BM) {
        const int m = m0 + tid;
        rpos[tid] = (m < M) ? a.pos[row0 + m / kGroup] : -1;
        rm[tid] = -INFINITY;
        rl[tid] = 0.0f;
    }
    __syncthreads();

    int p_max = -1;
#pragma unroll
    for (int i = 0; i < BM; ++i) p_max = max(p_max, rpos[i]);
    if (p_max < 0) return;

    const int start_chunk = seg_spk >> 6;
    const int end_chunk = (p_max + 1 + CHUNK - 1) / CHUNK;
    const int step_splits = is_indep ? (prefix_splits + tail_splits) : tail_splits;
    const int first_chunk = start_chunk + s;

    float acc[MT][NT][4];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[t][n][0] = acc[t][n][1] = acc[t][n][2] = acc[t][n][3] = 0.0f;

    if (first_chunk < end_chunk) {
        const float qscale = a.scale * kLog2e;
        for (int idx = tid; idx < BM * HD; idx += 128) {
            const int i = idx / HD, d = idx - i * HD, m = m0 + i;
            const float v = (m < M) ? a.q[((size_t) (row0 + m / kGroup) * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * HD + d] * qscale : 0.0f;
            qs[i][d] = __float2half_rn(v);
        }

        const SegCaches& sc = seg_cache(a.seg, seg);
        const uint8_t* kbase = static_cast<const uint8_t*>(sc.k) + (size_t) kvh * kRowBytes;
        const uint8_t* vbase = static_cast<const uint8_t*>(sc.v) + (size_t) kvh * kRowBytes;
        const int32_t* bt = sc.block_table;

        uint4 pbuf[NI];
        uint2 sc_raw[NI];
        unsigned pmask = 0u;
        cascade_fetch_chunk<KV, NI>(kbase, bt, first_chunk * CHUNK, p_max, tid, pbuf, sc_raw, pmask);
        __syncthreads();

        for (int chunk = first_chunk; chunk < end_chunk; chunk += step_splits) {
            const int c0 = chunk * CHUNK;
            cascade_commit_chunk<KV, NI, LD>(pbuf, sc_raw, pmask, tid, lane, kvs);
            __syncthreads();

            cascade_fetch_chunk<KV, NI>(vbase, bt, c0, p_max, tid, pbuf, sc_raw, pmask);

            for (int nc = warp; nc < CHUNK / 8; nc += 4) {
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int k = 0; k < HD; k += 16) {
                        unsigned a0, a1, a2, a3, b0, b1;
                        ldsm_x4(a0, a1, a2, a3, &qs[t * 16 + (lane & 15)][k + (lane >> 4) * 8]);
                        ldsm_x2(b0, b1, &kvs[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                        mma16816(s4, a0, a1, a2, a3, b0, b1);
                    }
                    sp[t * 16 + g].s[nc * 8 + 2 * c] = s4[0];
                    sp[t * 16 + g].s[nc * 8 + 2 * c + 1] = s4[1];
                    sp[t * 16 + g + 8].s[nc * 8 + 2 * c] = s4[2];
                    sp[t * 16 + g + 8].s[nc * 8 + 2 * c + 1] = s4[3];
                }
            }
            __syncthreads();

            cascade_commit_chunk<KV, NI, LD>(pbuf, sc_raw, pmask, tid, lane, kvs);
            if (chunk + step_splits < end_chunk) {
                cascade_fetch_chunk<KV, NI>(kbase, bt, (chunk + step_splits) * CHUNK, p_max, tid, pbuf, sc_raw, pmask);
            }

            for (int i = warp; i < BM; i += 4) {
                const int p = rpos[i];
                const int m = m0 + i;
                const bool maybe_rel = p >= 0 && (p - c0) < (kExtent + CHUNK);
                const float* rptr = (maybe_rel && m < M)
                                        ? (a.r + ((size_t) (row0 + m / kGroup) * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * kRel)
                                        : nullptr;
                float pv_row[CHUNK / 32], mx = -INFINITY;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const int cc = lane + 32 * u;
                    const int key = c0 + cc;
                    float val = -INFINITY;
                    if (p >= 0 && key <= p) {
                        val = sp[i].s[cc];
                        if (maybe_rel) {
                            const int dist = p - key;
                            if (dist < kExtent) {
                                float b = 0.0f;
#pragma unroll
                                for (int ri = 0; ri < kRel; ++ri)
                                    b = fmaf(__fmul_rn(__ldg(rptr + ri), kLog2e), __ldg(a.rel_table + ri * kExtent + dist), b);
                                val += b;
                            }
                        }
                    }
                    pv_row[u] = val;
                    mx = fmaxf(mx, val);
                }
                mx = warp_max(mx);
                const float mold = rm[i], mnew = fmaxf(mold, mx);
                float l = 0.0f;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const float pr = (pv_row[u] == -INFINITY) ? 0.0f : exp2f(pv_row[u] - mnew);
                    sp[i].p[lane + 32 * u] = __float2half_rn(pr);
                    l += pr;
                }
                l = warp_sum(l);
                if (lane == 0) {
                    const float alpha = (mx == -INFINITY) ? 1.0f : (mold == -INFINITY ? 0.0f : exp2f(mold - mnew));
                    ra[i] = alpha;
                    if (mx > -INFINITY) {
                        rl[i] = fmaf(rl[i], alpha, l);
                        rm[i] = mnew;
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const float ag = ra[t * 16 + g], ag8 = ra[t * 16 + g + 8];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    acc[t][n][0] *= ag;
                    acc[t][n][1] *= ag;
                    acc[t][n][2] *= ag8;
                    acc[t][n][3] *= ag8;
                }
            }
#pragma unroll
            for (int kk = 0; kk < CHUNK; kk += 16) {
                unsigned b0[NT], b1[NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) ldsm_x2_t(b0[n], b1[n], &kvs[kk + (lane & 15)][warp * (HD / 4) + n * 8]);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    unsigned a0, a1, a2, a3;
                    ldsm_x4(a0, a1, a2, a3, &sp[t * 16 + (lane & 15)].p[kk + (lane >> 4) * 8]);
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma16816(acc[t][n], a0, a1, a2, a3, b0[n], b1[n]);
                }
            }
            __syncthreads();
        }
    }

    const int out_s = is_indep ? s : (prefix_splits + s);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int i = t * 16 + g + 8 * hr, m = m0 + i;
            if (m >= M) continue;
            const int r = row0 + m / kGroup, hg = m % kGroup;
            const size_t slot = ((size_t) r * kHeads + (size_t) kvh * kGroup + hg) * z_stride + out_s;
            if (warp == 0 && c == 0) {
                part_ml[slot * 2] = (rm[i] == -INFINITY) ? -INFINITY : rm[i] * kLn2;
                part_ml[slot * 2 + 1] = rl[i];
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int d = warp * (HD / 4) + n * 8 + 2 * c;
                part_acc[slot * HD + d] = (rm[i] == -INFINITY) ? 0.0f : acc[t][n][2 * hr];
                part_acc[slot * HD + d + 1] = (rm[i] == -INFINITY) ? 0.0f : acc[t][n][2 * hr + 1];
            }
        }
    }
}

template <CascadeKv KV>
void launch_cascade_multi_typed(const AttnArgs& a, int nseg, int max_seg_rows, int prefix_splits, int tail_splits,
                                int z_stride, float* part_ml, float* part_acc, cudaStream_t s) {
    const dim3 pgrid((unsigned) a.cascade_total_tiles, kKvHeads, (unsigned) prefix_splits);
    bk::launch_pdl(attn_cascade_prefix_multi_fa2_kernel<KV>, pgrid, dim3(128), 0, s, a, prefix_splits, z_stride,
                   part_ml, part_acc);

    const int tail_bm = max_seg_rows * kGroup > 16 ? 32 : 16;
    const int tiles_per_seg = (max_seg_rows * kGroup + tail_bm - 1) / tail_bm;
    const int tail_z = a.cascade_has_independent ? (prefix_splits + tail_splits) : tail_splits;
    const dim3 tgrid((unsigned) (nseg * tiles_per_seg), kKvHeads, (unsigned) tail_z);
    if (tail_bm == 32) {
        bk::launch_pdl(attn_cascade_tail_multi_kernel<KV, 32>, tgrid, dim3(128), 0, s, a, tiles_per_seg,
                       prefix_splits, tail_splits, z_stride, part_ml, part_acc);
    } else {
        bk::launch_pdl(attn_cascade_tail_multi_kernel<KV, 16>, tgrid, dim3(128), 0, s, a, tiles_per_seg,
                       prefix_splits, tail_splits, z_stride, part_ml, part_acc);
    }
}

}  // namespace
}  // namespace basalt::models::inkling2
