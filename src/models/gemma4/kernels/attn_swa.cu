// src/models/gemma4/kernels/attn_swa.cu - Segment-Batched Single-Pass FlashAttention Decode Kernel
// for Gemma-4 Sliding-Window Attention layers (HD=256, !k_eq_v, KvType::F8, window=1024) on NVIDIA Blackwell.
//
// Key design:
//   - All rows of a segment (1..8 consecutive draft rows x G=2 heads = up to 16 query rows) share ONE CTA per
//     (segment, kv_head), reading that user's 1,024-token SWA ring ONCE instead of 5x and packing all rows into
//     a single m16n8k16 Tensor-Core tile (up to 100% tile utilization vs 12.5%).
//   - Zero split-K and zero attn_merge_kernel: 64 users x 8 kv_heads = 512 CTAs (vs 163,840 CTAs in attn_mma),
//     ~41.5 KiB shared memory (2 CTAs/SM on Blackwell), 100% coalesced 16-byte global loads overlapped with QK MMA.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/gemma4/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::gemma4 {
namespace {

namespace bk = basalt::kernels;

constexpr int kSwaHD = 256;
constexpr int kSwaBN = 32;
constexpr int kSwaDS = 4;
constexpr int kSwaSW = kSwaHD / kSwaDS;       // 64 dims per warp
constexpr int kSwaThreads = kSwaDS * 32;      // 128 threads = 4 warps
constexpr int kSwaVLd = kSwaHD + 8;           // 264 halfs (bank-conflict-free for ldmatrix.x4.trans)
constexpr int kSwaSxLd = kSwaBN + 4;          // 36 floats
constexpr float kLog2e = 1.4426950408889634f;

constexpr size_t kSwaSmem =
    (size_t) kSwaBN * kSwaHD * 2 +            // Kt[32][256] FP16 swizzled (16 KiB)
    (size_t) kSwaBN * kSwaVLd * 2 +           // Vt[32][264] FP16 padded   (16.5 KiB)
    (size_t) kSwaDS * 16 * kSwaSxLd * 4;      // sx[4][16][36] FP32        (9.0 KiB) -> total 41.5 KiB (2 CTAs/SM)

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gemma4 swa ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ __half2 fp8x2_to_h2(uint16_t bits) {
    return __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) bits, __NV_E4M3));
}
// 128-byte swizzle inside Kt[32][512 B] (preserves 16B alignment for vectorized stores and ldmatrix).
__device__ __forceinline__ int sw_swa(int row, int byte_col) {
    return row * (kSwaHD * 2) + (byte_col ^ ((row & 7) << 4));
}

__global__ void __launch_bounds__(kSwaThreads, 2)
attn_decode_swa_f8_kernel(Attn a, int rows, int rows_per_tile) {
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    uint8_t* Kt_b = sm;
    __half* Vt = reinterpret_cast<__half*>(Kt_b + (size_t) kSwaBN * kSwaHD * 2);
    float* sx = reinterpret_cast<float*>(Vt + (size_t) kSwaBN * kSwaVLd);

    const bk::WindowSegs& at = a.kv.at_d ? *a.kv.at_d : a.kv.at;
    const SegKv* ctab = a.kv.c_d ? a.kv.c_d : a.kv.c;
    const int n_segs = at.n > 0 ? at.n : 1;
    const int seg = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int rtile = (int) blockIdx.z;
    if (seg >= n_segs) return;

    const int seg_r0 = at.n > 0 ? at.row0[seg] : 0;
    const int seg_r1 = at.n > 0 ? at.row0[seg + 1] : rows;
    const int r_start = seg_r0 + rtile * rows_per_tile;
    if (r_start >= seg_r1) return;
    const int r_end = min(seg_r1, r_start + rows_per_tile);
    const int r_cnt = r_end - r_start;

    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const int M = r_cnt * G;
    const SegKv cache = ctab[seg];
    const int cap = (int) cache.cap;
    const int64_t k_cs = cache.cs;
    const int64_t v_cs = cache.vcs;
    const uint8_t* k_ptr = static_cast<const uint8_t*>(cache.k);
    const uint8_t* v_ptr = static_cast<const uint8_t*>(cache.v);

    int min_pos = a.pos[r_start];
    int max_pos = min_pos;
    for (int r = r_start + 1; r < r_end; ++r) {
        const int p = a.pos[r];
        min_pos = min(min_pos, p);
        max_pos = max(max_pos, p);
    }
    const int k_lo = max(0, min_pos - sh.window + 1);
    const int k_hi = max_pos;
    if (k_hi < k_lo) return;

    const int tid = (int) threadIdx.x;
    const int ds = tid >> 5;       // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;       // 0..7
    const int c = lane & 3;        // 0..3

    constexpr int KS = kSwaSW / 16;   // 4
    constexpr int NT = kSwaSW / 8;    // 8

    int rrow[2], rhead[2], rpos[2], rmin[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int m = g + 8 * e;
        rok[e] = m < M;
        const int rg = r_start + (rok[e] ? (m / G) : 0);
        rrow[e] = rg;
        rhead[e] = kvh * G + (rok[e] ? (m % G) : 0);
        rpos[e] = rok[e] ? a.pos[rg] : -1;
        rmin[e] = rok[e] ? max(0, rpos[e] - sh.window + 1) : 0;
    }

    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int e = ri & 1;
            const int d = ds * kSwaSW + ks * 16 + 2 * c + (ri >> 1) * 8;
            if (rok[e]) {
                const float2 qv = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * kSwaHD + d);
                qf[ks][ri] = pack_h2(qv.x, qv.y);
            } else {
                qf[ks][ri] = 0u;
            }
        }
    }

    float acc[NT][4];
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
    float rm[2] = {-INFINITY, -INFINITY};
    float rl[2] = {0.0f, 0.0f};

    float* sx_own = sx + (size_t) ds * 16 * kSwaSxLd;
    const int b_row_off = lane & 7;
    const int b_col_off = ((lane >> 3) & 1) * 16;

    // Precompute per-thread (j, col16) and eliminate all integer modulo divisions in the hot loop.
    int lj[4], lcol[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * kSwaThreads;
        lj[it] = idx >> 4;            // 0..31
        lcol[it] = (idx & 15) << 4;   // 0..240 step 16
    }
    const int64_t k_stride = k_cs ? k_cs : (int64_t) sh.n_kv * kSwaHD;
    const int64_t v_stride = v_cs ? v_cs : (int64_t) sh.n_kv * kSwaHD;
    const uint8_t* k_head = k_ptr + (size_t) kvh * kSwaHD;
    const uint8_t* v_head = v_ptr + (size_t) kvh * kSwaHD;
    int cell0 = k_lo % cap;
    // Prefetch first chunk's K into registers before loop.
    uint4 k_raw[4];
    int lcell[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int c_idx = cell0 + lj[it];
        if (c_idx >= cap) c_idx -= cap;
        lcell[it] = c_idx;
        const int key = k_lo + lj[it];
        k_raw[it] = (key <= k_hi) ? *reinterpret_cast<const uint4*>(k_head + (int64_t) c_idx * k_stride + lcol[it])
                                  : make_uint4(0u, 0u, 0u, 0u);
    }

    for (int k0 = k_lo; k0 <= k_hi; k0 += kSwaBN) {
        // 1. Convert prefetched K[32][256] FP8 -> FP16 -> swizzled Kt_b.
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = lj[it];
            const int col16 = lcol[it];
            const uint4 raw = k_raw[it];
            const __half2 h0 = fp8x2_to_h2((uint16_t) (raw.x & 0xFFFFu));
            const __half2 h1 = fp8x2_to_h2((uint16_t) (raw.x >> 16));
            const __half2 h2 = fp8x2_to_h2((uint16_t) (raw.y & 0xFFFFu));
            const __half2 h3 = fp8x2_to_h2((uint16_t) (raw.y >> 16));
            const __half2 h4 = fp8x2_to_h2((uint16_t) (raw.z & 0xFFFFu));
            const __half2 h5 = fp8x2_to_h2((uint16_t) (raw.z >> 16));
            const __half2 h6 = fp8x2_to_h2((uint16_t) (raw.w & 0xFFFFu));
            const __half2 h7 = fp8x2_to_h2((uint16_t) (raw.w >> 16));
            uint4 o0, o1;
            o0.x = *reinterpret_cast<const uint32_t*>(&h0);
            o0.y = *reinterpret_cast<const uint32_t*>(&h1);
            o0.z = *reinterpret_cast<const uint32_t*>(&h2);
            o0.w = *reinterpret_cast<const uint32_t*>(&h3);
            o1.x = *reinterpret_cast<const uint32_t*>(&h4);
            o1.y = *reinterpret_cast<const uint32_t*>(&h5);
            o1.z = *reinterpret_cast<const uint32_t*>(&h6);
            o1.w = *reinterpret_cast<const uint32_t*>(&h7);
            *reinterpret_cast<uint4*>(Kt_b + sw_swa(j, col16 * 2)) = o0;
            *reinterpret_cast<uint4*>(Kt_b + sw_swa(j, col16 * 2 + 16)) = o1;
        }
        __syncthreads();

        // 2. Issue V[32][256] FP8 loads into registers to overlap global memory latency with QK MMA!
        uint4 v_raw[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int key = k0 + lj[it];
            if (key <= k_hi) {
                v_raw[it] = *reinterpret_cast<const uint4*>(v_head + (int64_t) lcell[it] * v_stride + lcol[it]);
            } else {
                v_raw[it] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cell0 += kSwaBN;
        if (cell0 >= cap) cell0 -= cap;

        // 3. QK GEMM: [16, 64] x [32, 64]^T in FP16 -> s_reg[4][4] (32 keys).
        float s_reg[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const int k_byte = (ds * kSwaSW + ks * 16) * 2 + b_col_off;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                unsigned b0, b1;
                ldsm2(b0, b1, su(Kt_b + sw_swa(nt * 8 + b_row_off, k_byte)));
                mma16816(s_reg[nt], qf[ks], b0, b1);
            }
        }

        // Write partial QK scores AND convert V into Vt before a single shared __syncthreads()!
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            *reinterpret_cast<float2*>(sx_own + g * kSwaSxLd + nt * 8 + 2 * c) = make_float2(s_reg[nt][0], s_reg[nt][1]);
            *reinterpret_cast<float2*>(sx_own + (g + 8) * kSwaSxLd + nt * 8 + 2 * c) = make_float2(s_reg[nt][2], s_reg[nt][3]);
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = lj[it];
            const int col16 = lcol[it];
            const uint4 raw = v_raw[it];
            const __half2 h0 = fp8x2_to_h2((uint16_t) (raw.x & 0xFFFFu));
            const __half2 h1 = fp8x2_to_h2((uint16_t) (raw.x >> 16));
            const __half2 h2 = fp8x2_to_h2((uint16_t) (raw.y & 0xFFFFu));
            const __half2 h3 = fp8x2_to_h2((uint16_t) (raw.y >> 16));
            const __half2 h4 = fp8x2_to_h2((uint16_t) (raw.z & 0xFFFFu));
            const __half2 h5 = fp8x2_to_h2((uint16_t) (raw.z >> 16));
            const __half2 h6 = fp8x2_to_h2((uint16_t) (raw.w & 0xFFFFu));
            const __half2 h7 = fp8x2_to_h2((uint16_t) (raw.w >> 16));
            uint4 o0, o1;
            o0.x = *reinterpret_cast<const uint32_t*>(&h0);
            o0.y = *reinterpret_cast<const uint32_t*>(&h1);
            o0.z = *reinterpret_cast<const uint32_t*>(&h2);
            o0.w = *reinterpret_cast<const uint32_t*>(&h3);
            o1.x = *reinterpret_cast<const uint32_t*>(&h4);
            o1.y = *reinterpret_cast<const uint32_t*>(&h5);
            o1.z = *reinterpret_cast<const uint32_t*>(&h6);
            o1.w = *reinterpret_cast<const uint32_t*>(&h7);
            __half* vdst = Vt + (size_t) j * kSwaVLd + col16;
            *reinterpret_cast<uint4*>(vdst) = o0;
            *reinterpret_cast<uint4*>(vdst + 8) = o1;
        }
        __syncthreads();

        // Prefetch NEXT chunk's K right before Softmax + PV MMA to hide HBM latency!
        const int next_k0 = k0 + kSwaBN;
        if (next_k0 <= k_hi) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                int c_idx = cell0 + lj[it];
                if (c_idx >= cap) c_idx -= cap;
                lcell[it] = c_idx;
                const int key = next_k0 + lj[it];
                k_raw[it] = (key <= k_hi) ? *reinterpret_cast<const uint4*>(k_head + (int64_t) c_idx * k_stride + lcol[it])
                                          : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 4. Online FP32 softmax with exact per-row causal & sliding-window masking.
        float p[2][4][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[4][2];
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int off = (g + 8 * e) * kSwaSxLd + nt * 8 + 2 * c;
                const float2 s0 = *reinterpret_cast<const float2*>(sx + off);
                const float2 s1 = *reinterpret_cast<const float2*>(sx + 16 * kSwaSxLd + off);
                const float2 s2 = *reinterpret_cast<const float2*>(sx + 32 * kSwaSxLd + off);
                const float2 s3 = *reinterpret_cast<const float2*>(sx + 48 * kSwaSxLd + off);
                const int key0 = k0 + nt * 8 + 2 * c;
                const int key1 = key0 + 1;
                const bool ok0 = rok[e] && (key0 >= rmin[e]) && (key0 <= rpos[e]);
                const bool ok1 = rok[e] && (key1 >= rmin[e]) && (key1 <= rpos[e]);
                v[nt][0] = ok0 ? (s0.x + s1.x + s2.x + s3.x) * kLog2e : -INFINITY;
                v[nt][1] = ok1 ? (s0.y + s1.y + s2.y + s3.y) * kLog2e : -INFINITY;
                mx = fmaxf(mx, fmaxf(v[nt][0], v[nt][1]));
            }
            mx = quad_max(mx);
            const float mn = fmaxf(rm[e], mx);
            const float corr = (rm[e] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2f(rm[e] - mn);
            float sum = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                p[e][nt][0] = (v[nt][0] == -INFINITY) ? 0.0f : exp2f(v[nt][0] - mn);
                p[e][nt][1] = (v[nt][1] == -INFINITY) ? 0.0f : exp2f(v[nt][1] - mn);
                sum += p[e][nt][0] + p[e][nt][1];
            }
            rl[e] = fmaf(rl[e], corr, quad_sum(sum));
            rm[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                acc[dt][2 * e] *= corr;
                acc[dt][2 * e + 1] *= corr;
            }
        }

        // 5. PV GEMM: [16, 32] x [32, 64] via 2 x m16n8k16 steps with ldmatrix.x4.trans!
        const unsigned pa0[4] = {pack_h2(p[0][0][0], p[0][0][1]), pack_h2(p[1][0][0], p[1][0][1]),
                                 pack_h2(p[0][1][0], p[0][1][1]), pack_h2(p[1][1][0], p[1][1][1])};
        const unsigned pa1[4] = {pack_h2(p[0][2][0], p[0][2][1]), pack_h2(p[1][2][0], p[1][2][1]),
                                 pack_h2(p[0][3][0], p[0][3][1]), pack_h2(p[1][3][0], p[1][3][1])};
        const int v_row_off = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int v_col_base = ds * kSwaSW + (lane >> 4) * 8;
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, Vt + (size_t) v_row_off * kSwaVLd + v_col_base + dt * 8);
            mma16816(acc[dt], pa0, b0, b1);
            mma16816(acc[dt + 1], pa0, b2, b3);
            ldsm_x4_t(b0, b1, b2, b3, Vt + (size_t) (16 + v_row_off) * kSwaVLd + v_col_base + dt * 8);
            mma16816(acc[dt], pa1, b0, b1);
            mma16816(acc[dt + 1], pa1, b2, b3);
        }
        __syncthreads();
    }

    // 6. Single-pass normalized epilogue straight to a.out (FP32) or a.act (BF16) — ZERO merge kernel!
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (!rok[e]) continue;
        const float inv_l = rl[e] > 0.0f ? 1.0f / rl[e] : 0.0f;
        const size_t base = ((size_t) rrow[e] * sh.n_head + rhead[e]) * kSwaHD + ds * kSwaSW + 2 * c;
        if (a.act) {
            uint16_t* dst = static_cast<uint16_t*>(a.act) + base;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                dst[dt * 8] = bk::bf16_from_f32(acc[dt][2 * e] * inv_l);
                dst[dt * 8 + 1] = bk::bf16_from_f32(acc[dt][2 * e + 1] * inv_l);
            }
        } else {
            float* dst = a.out + base;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                *reinterpret_cast<float2*>(dst + dt * 8) = make_float2(acc[dt][2 * e] * inv_l, acc[dt][2 * e + 1] * inv_l);
            }
        }
    }
}

__device__ __forceinline__ float ex2_fast_swa(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// ---- Shared-Prefix SWA Cascade Phase 1: reads shared prefix keys [k_lo..prefix_keys) ONCE per family from ref_seg ----
__global__ void __launch_bounds__(kSwaThreads, 2)
attn_swa_cascade_prefix_kernel(Attn a, const CascadePlan* plan_d, int total_swa_tiles) {
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    uint8_t* Kt_b = sm;
    __half* Vt = reinterpret_cast<__half*>(Kt_b + (size_t) kSwaBN * kSwaHD * 2);
    float* sx = reinterpret_cast<float*>(Vt + (size_t) kSwaBN * kSwaVLd);

    const CascadePlan& plan = *plan_d;
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    int tile_rem = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    if (tile_rem >= total_swa_tiles) return;

    int gid = -1;
    for (int gi = 0; gi < plan.n_groups; ++gi) {
        const int gtiles = (plan.groups[gi].n_rows * G + 15) / 16;
        if (tile_rem < gtiles) {
            gid = gi;
            break;
        }
        tile_rem -= gtiles;
    }
    if (gid < 0) return;

    const CascadeGroup& grp = plan.groups[gid];
    const int M = grp.n_rows * G;
    const int m0 = tile_rem * 16;
    if (m0 >= M) return;

    const SegKv* ctab = a.kv.c_d ? a.kv.c_d : a.kv.c;
    const SegKv cache = ctab[grp.ref_seg];
    const int cap = (int) cache.cap;
    const int64_t k_stride = cache.cs ? cache.cs : (int64_t) sh.n_kv * kSwaHD;
    const int64_t v_stride = cache.vcs ? cache.vcs : (int64_t) sh.n_kv * kSwaHD;
    const uint8_t* k_head = static_cast<const uint8_t*>(cache.k) + (size_t) kvh * kSwaHD;
    const uint8_t* v_head = static_cast<const uint8_t*>(cache.v) + (size_t) kvh * kSwaHD;

    const int pkeys = grp.prefix_keys;
    const int r_begin = m0 / G;
    const int r_end = min(grp.n_rows, (m0 + 16 + G - 1) / G);
    int min_pos = a.pos[plan.row_ids[grp.row_start + r_begin]];
    for (int ri = r_begin + 1; ri < r_end; ++ri) {
        min_pos = min(min_pos, (int) a.pos[plan.row_ids[grp.row_start + ri]]);
    }
    const int k_lo = max(0, min_pos - sh.window + 1);
    const int k_hi = pkeys - 1;

    const int tid = (int) threadIdx.x;
    const int ds = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    constexpr int KS = kSwaSW / 16;   // 4
    constexpr int NT = kSwaSW / 8;    // 8

    int rrow[2], rhead[2], rpos[2], rmin[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int m = m0 + g + 8 * e;
        rok[e] = m < M;
        const int rr = rok[e] ? (int) plan.row_ids[grp.row_start + m / G] : 0;
        rrow[e] = rr;
        rhead[e] = kvh * G + (rok[e] ? (m % G) : 0);
        rpos[e] = rok[e] ? a.pos[rr] : -1;
        rmin[e] = rok[e] ? max(0, rpos[e] - sh.window + 1) : 0;
    }

    float acc[NT][4];
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
    float rm[2] = {-INFINITY, -INFINITY};
    float rl[2] = {0.0f, 0.0f};

    if (k_lo <= k_hi) {
        unsigned qf[KS][4];
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int e = ri & 1;
                const int d = ds * kSwaSW + ks * 16 + 2 * c + (ri >> 1) * 8;
                if (rok[e]) {
                    const float2 qv = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * kSwaHD + d);
                    qf[ks][ri] = pack_h2(qv.x, qv.y);
                } else {
                    qf[ks][ri] = 0u;
                }
            }
        }

        float* sx_own = sx + (size_t) ds * 16 * kSwaSxLd;
        const int b_row_off = lane & 7;
        const int b_col_off = ((lane >> 3) & 1) * 16;

        int lj[4], lcol[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * kSwaThreads;
            lj[it] = idx >> 4;
            lcol[it] = (idx & 15) << 4;
        }
        int cell0 = k_lo % cap;
        uint4 k_raw[4];
        int lcell[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int c_idx = cell0 + lj[it];
            if (c_idx >= cap) c_idx -= cap;
            lcell[it] = c_idx;
            const int key = k_lo + lj[it];
            k_raw[it] = (key <= k_hi) ? *reinterpret_cast<const uint4*>(k_head + (int64_t) c_idx * k_stride + lcol[it])
                                      : make_uint4(0u, 0u, 0u, 0u);
        }

        for (int k0 = k_lo; k0 <= k_hi; k0 += kSwaBN) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = lj[it], col16 = lcol[it];
                const uint4 raw = k_raw[it];
                const __half2 h0 = fp8x2_to_h2((uint16_t) (raw.x & 0xFFFFu));
                const __half2 h1 = fp8x2_to_h2((uint16_t) (raw.x >> 16));
                const __half2 h2 = fp8x2_to_h2((uint16_t) (raw.y & 0xFFFFu));
                const __half2 h3 = fp8x2_to_h2((uint16_t) (raw.y >> 16));
                const __half2 h4 = fp8x2_to_h2((uint16_t) (raw.z & 0xFFFFu));
                const __half2 h5 = fp8x2_to_h2((uint16_t) (raw.z >> 16));
                const __half2 h6 = fp8x2_to_h2((uint16_t) (raw.w & 0xFFFFu));
                const __half2 h7 = fp8x2_to_h2((uint16_t) (raw.w >> 16));
                uint4 o0, o1;
                o0.x = *reinterpret_cast<const uint32_t*>(&h0); o0.y = *reinterpret_cast<const uint32_t*>(&h1);
                o0.z = *reinterpret_cast<const uint32_t*>(&h2); o0.w = *reinterpret_cast<const uint32_t*>(&h3);
                o1.x = *reinterpret_cast<const uint32_t*>(&h4); o1.y = *reinterpret_cast<const uint32_t*>(&h5);
                o1.z = *reinterpret_cast<const uint32_t*>(&h6); o1.w = *reinterpret_cast<const uint32_t*>(&h7);
                *reinterpret_cast<uint4*>(Kt_b + sw_swa(j, col16 * 2)) = o0;
                *reinterpret_cast<uint4*>(Kt_b + sw_swa(j, col16 * 2 + 16)) = o1;
            }
            __syncthreads();

            uint4 v_raw[4];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int key = k0 + lj[it];
                v_raw[it] = (key <= k_hi) ? *reinterpret_cast<const uint4*>(v_head + (int64_t) lcell[it] * v_stride + lcol[it])
                                          : make_uint4(0u, 0u, 0u, 0u);
            }
            cell0 += kSwaBN;
            if (cell0 >= cap) cell0 -= cap;

            float s_reg[4][4] = {};
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                const int k_byte = (ds * kSwaSW + ks * 16) * 2 + b_col_off;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    unsigned b0, b1;
                    ldsm2(b0, b1, su(Kt_b + sw_swa(nt * 8 + b_row_off, k_byte)));
                    mma16816(s_reg[nt], qf[ks], b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                *reinterpret_cast<float2*>(sx_own + g * kSwaSxLd + nt * 8 + 2 * c) = make_float2(s_reg[nt][0], s_reg[nt][1]);
                *reinterpret_cast<float2*>(sx_own + (g + 8) * kSwaSxLd + nt * 8 + 2 * c) = make_float2(s_reg[nt][2], s_reg[nt][3]);
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = lj[it], col16 = lcol[it];
                const uint4 raw = v_raw[it];
                const __half2 h0 = fp8x2_to_h2((uint16_t) (raw.x & 0xFFFFu));
                const __half2 h1 = fp8x2_to_h2((uint16_t) (raw.x >> 16));
                const __half2 h2 = fp8x2_to_h2((uint16_t) (raw.y & 0xFFFFu));
                const __half2 h3 = fp8x2_to_h2((uint16_t) (raw.y >> 16));
                const __half2 h4 = fp8x2_to_h2((uint16_t) (raw.z & 0xFFFFu));
                const __half2 h5 = fp8x2_to_h2((uint16_t) (raw.z >> 16));
                const __half2 h6 = fp8x2_to_h2((uint16_t) (raw.w & 0xFFFFu));
                const __half2 h7 = fp8x2_to_h2((uint16_t) (raw.w >> 16));
                uint4 o0, o1;
                o0.x = *reinterpret_cast<const uint32_t*>(&h0); o0.y = *reinterpret_cast<const uint32_t*>(&h1);
                o0.z = *reinterpret_cast<const uint32_t*>(&h2); o0.w = *reinterpret_cast<const uint32_t*>(&h3);
                o1.x = *reinterpret_cast<const uint32_t*>(&h4); o1.y = *reinterpret_cast<const uint32_t*>(&h5);
                o1.z = *reinterpret_cast<const uint32_t*>(&h6); o1.w = *reinterpret_cast<const uint32_t*>(&h7);
                __half* vdst = Vt + (size_t) j * kSwaVLd + col16;
                *reinterpret_cast<uint4*>(vdst) = o0;
                *reinterpret_cast<uint4*>(vdst + 8) = o1;
            }
            __syncthreads();

            const int next_k0 = k0 + kSwaBN;
            if (next_k0 <= k_hi) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int c_idx = cell0 + lj[it];
                    if (c_idx >= cap) c_idx -= cap;
                    lcell[it] = c_idx;
                    const int key = next_k0 + lj[it];
                    k_raw[it] = (key <= k_hi) ? *reinterpret_cast<const uint4*>(k_head + (int64_t) c_idx * k_stride + lcol[it])
                                              : make_uint4(0u, 0u, 0u, 0u);
                }
            }

            float p[2][4][2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v[4][2];
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int off = (g + 8 * e) * kSwaSxLd + nt * 8 + 2 * c;
                    const float2 s0 = *reinterpret_cast<const float2*>(sx + off);
                    const float2 s1 = *reinterpret_cast<const float2*>(sx + 16 * kSwaSxLd + off);
                    const float2 s2 = *reinterpret_cast<const float2*>(sx + 32 * kSwaSxLd + off);
                    const float2 s3 = *reinterpret_cast<const float2*>(sx + 48 * kSwaSxLd + off);
                    const int key0 = k0 + nt * 8 + 2 * c;
                    const int key1 = key0 + 1;
                    const bool ok0 = rok[e] && (key0 >= rmin[e]) && (key0 <= k_hi) && (key0 <= rpos[e]);
                    const bool ok1 = rok[e] && (key1 >= rmin[e]) && (key1 <= k_hi) && (key1 <= rpos[e]);
                    v[nt][0] = ok0 ? (s0.x + s1.x + s2.x + s3.x) * kLog2e : -INFINITY;
                    v[nt][1] = ok1 ? (s0.y + s1.y + s2.y + s3.y) * kLog2e : -INFINITY;
                    mx = fmaxf(mx, fmaxf(v[nt][0], v[nt][1]));
                }
                mx = quad_max(mx);
                const float mn = fmaxf(rm[e], mx);
                const float corr = (rm[e] == -INFINITY || mn == -INFINITY) ? 0.0f : ex2_fast_swa(rm[e] - mn);
                float sum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    p[e][nt][0] = (v[nt][0] == -INFINITY) ? 0.0f : ex2_fast_swa(v[nt][0] - mn);
                    p[e][nt][1] = (v[nt][1] == -INFINITY) ? 0.0f : ex2_fast_swa(v[nt][1] - mn);
                    sum += p[e][nt][0] + p[e][nt][1];
                }
                rl[e] = fmaf(rl[e], corr, quad_sum(sum));
                rm[e] = mn;
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    acc[dt][2 * e] *= corr;
                    acc[dt][2 * e + 1] *= corr;
                }
            }

            const unsigned pa0[4] = {pack_h2(p[0][0][0], p[0][0][1]), pack_h2(p[1][0][0], p[1][0][1]),
                                     pack_h2(p[0][1][0], p[0][1][1]), pack_h2(p[1][1][0], p[1][1][1])};
            const unsigned pa1[4] = {pack_h2(p[0][2][0], p[0][2][1]), pack_h2(p[1][2][0], p[1][2][1]),
                                     pack_h2(p[0][3][0], p[0][3][1]), pack_h2(p[1][3][0], p[1][3][1])};
            const int v_row_off = (lane & 7) + ((lane >> 3) & 1) * 8;
            const int v_col_base = ds * kSwaSW + (lane >> 4) * 8;
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, Vt + (size_t) v_row_off * kSwaVLd + v_col_base + dt * 8);
                mma16816(acc[dt], pa0, b0, b1);
                mma16816(acc[dt + 1], pa0, b2, b3);
                ldsm_x4_t(b0, b1, b2, b3, Vt + (size_t) (16 + v_row_off) * kSwaVLd + v_col_base + dt * 8);
                mma16816(acc[dt], pa1, b0, b1);
                mma16816(acc[dt + 1], pa1, b2, b3);
            }
            __syncthreads();
        }
    }

    // Store single-slot unnormalized partial (rm_log2, rl, acc[256]) into a.scratch for Phase 2 to resume directly!
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (!rok[e]) continue;
        float* dst = a.scratch + ((size_t) rrow[e] * sh.n_head + rhead[e]) * (kSwaHD + 2);
        if (ds == 0 && c == 0) {
            dst[0] = rm[e];
            dst[1] = rl[e];
        }
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            *reinterpret_cast<float2*>(dst + 2 + ds * kSwaSW + dt * 8 + 2 * c) = make_float2(acc[dt][2 * e], acc[dt][2 * e + 1]);
        }
    }
}

// ---- Shared-Prefix SWA Cascade Phase 2: resumes online softmax from Phase 1 over only each segment's unique tail -----
__global__ void __launch_bounds__(kSwaThreads, 2)
attn_swa_cascade_tail_kernel(Attn a, const CascadePlan* plan_d, int rows, int rows_per_tile) {
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    uint8_t* Kt_b = sm;
    __half* Vt = reinterpret_cast<__half*>(Kt_b + (size_t) kSwaBN * kSwaHD * 2);
    float* sx = reinterpret_cast<float*>(Vt + (size_t) kSwaBN * kSwaVLd);

    const bk::WindowSegs& at = a.kv.at_d ? *a.kv.at_d : a.kv.at;
    const SegKv* ctab = a.kv.c_d ? a.kv.c_d : a.kv.c;
    const int n_segs = at.n > 0 ? at.n : 1;
    const int seg = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int rtile = (int) blockIdx.z;
    if (seg >= n_segs) return;

    const int seg_r0 = at.n > 0 ? at.row0[seg] : 0;
    const int seg_r1 = at.n > 0 ? at.row0[seg + 1] : rows;
    const int r_start = seg_r0 + rtile * rows_per_tile;
    if (r_start >= seg_r1) return;
    const int r_end = min(seg_r1, r_start + rows_per_tile);
    const int r_cnt = r_end - r_start;

    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const int M = r_cnt * G;
    const SegKv cache = ctab[seg];
    const int cap = (int) cache.cap;
    const int64_t k_stride = cache.cs ? cache.cs : (int64_t) sh.n_kv * kSwaHD;
    const int64_t v_stride = cache.vcs ? cache.vcs : (int64_t) sh.n_kv * kSwaHD;
    const uint8_t* k_head = static_cast<const uint8_t*>(cache.k) + (size_t) kvh * kSwaHD;
    const uint8_t* v_head = static_cast<const uint8_t*>(cache.v) + (size_t) kvh * kSwaHD;

    int min_pos = a.pos[r_start];
    int max_pos = min_pos;
    for (int r = r_start + 1; r < r_end; ++r) {
        const int p = a.pos[r];
        min_pos = min(min_pos, p);
        max_pos = max(max_pos, p);
    }
    const int k_lo = max(0, min_pos - sh.window + 1);
    const int k_hi = max_pos;
    if (k_hi < k_lo) return;

    const int spk = plan_d->seg_prefix_keys[seg];
    const bool has_prefix = (spk > k_lo);
    const int k_start = has_prefix ? spk : k_lo;

    const int tid = (int) threadIdx.x;
    const int ds = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    constexpr int KS = kSwaSW / 16;   // 4
    constexpr int NT = kSwaSW / 8;    // 8

    int rrow[2], rhead[2], rpos[2], rmin[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int m = g + 8 * e;
        rok[e] = m < M;
        const int rg = r_start + (rok[e] ? (m / G) : 0);
        rrow[e] = rg;
        rhead[e] = kvh * G + (rok[e] ? (m % G) : 0);
        rpos[e] = rok[e] ? a.pos[rg] : -1;
        rmin[e] = rok[e] ? max(0, rpos[e] - sh.window + 1) : 0;
    }

    float acc[NT][4];
    float rm[2], rl[2];
    if (has_prefix) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (rok[e]) {
                const float* src = a.scratch + ((size_t) rrow[e] * sh.n_head + rhead[e]) * (kSwaHD + 2);
                rm[e] = src[0];
                rl[e] = src[1];
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    const float2 fv = *reinterpret_cast<const float2*>(src + 2 + ds * kSwaSW + dt * 8 + 2 * c);
                    acc[dt][2 * e] = fv.x;
                    acc[dt][2 * e + 1] = fv.y;
                }
            } else {
                rm[e] = -INFINITY;
                rl[e] = 0.0f;
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) acc[dt][2 * e] = acc[dt][2 * e + 1] = 0.0f;
            }
        }
    } else {
        rm[0] = rm[1] = -INFINITY;
        rl[0] = rl[1] = 0.0f;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
    }

    if (k_start <= k_hi) {
        unsigned qf[KS][4];
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int e = ri & 1;
                const int d = ds * kSwaSW + ks * 16 + 2 * c + (ri >> 1) * 8;
                if (rok[e]) {
                    const float2 qv = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * kSwaHD + d);
                    qf[ks][ri] = pack_h2(qv.x, qv.y);
                } else {
                    qf[ks][ri] = 0u;
                }
            }
        }

        float* sx_own = sx + (size_t) ds * 16 * kSwaSxLd;
        const int b_row_off = lane & 7;
        const int b_col_off = ((lane >> 3) & 1) * 16;

        int lj[4], lcol[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * kSwaThreads;
            lj[it] = idx >> 4;
            lcol[it] = (idx & 15) << 4;
        }
        int cell0 = k_start % cap;
        uint4 k_raw[4];
        int lcell[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int c_idx = cell0 + lj[it];
            if (c_idx >= cap) c_idx -= cap;
            lcell[it] = c_idx;
            const int key = k_start + lj[it];
            k_raw[it] = (key <= k_hi) ? *reinterpret_cast<const uint4*>(k_head + (int64_t) c_idx * k_stride + lcol[it])
                                      : make_uint4(0u, 0u, 0u, 0u);
        }

        for (int k0 = k_start; k0 <= k_hi; k0 += kSwaBN) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = lj[it], col16 = lcol[it];
                const uint4 raw = k_raw[it];
                const __half2 h0 = fp8x2_to_h2((uint16_t) (raw.x & 0xFFFFu));
                const __half2 h1 = fp8x2_to_h2((uint16_t) (raw.x >> 16));
                const __half2 h2 = fp8x2_to_h2((uint16_t) (raw.y & 0xFFFFu));
                const __half2 h3 = fp8x2_to_h2((uint16_t) (raw.y >> 16));
                const __half2 h4 = fp8x2_to_h2((uint16_t) (raw.z & 0xFFFFu));
                const __half2 h5 = fp8x2_to_h2((uint16_t) (raw.z >> 16));
                const __half2 h6 = fp8x2_to_h2((uint16_t) (raw.w & 0xFFFFu));
                const __half2 h7 = fp8x2_to_h2((uint16_t) (raw.w >> 16));
                uint4 o0, o1;
                o0.x = *reinterpret_cast<const uint32_t*>(&h0); o0.y = *reinterpret_cast<const uint32_t*>(&h1);
                o0.z = *reinterpret_cast<const uint32_t*>(&h2); o0.w = *reinterpret_cast<const uint32_t*>(&h3);
                o1.x = *reinterpret_cast<const uint32_t*>(&h4); o1.y = *reinterpret_cast<const uint32_t*>(&h5);
                o1.z = *reinterpret_cast<const uint32_t*>(&h6); o1.w = *reinterpret_cast<const uint32_t*>(&h7);
                *reinterpret_cast<uint4*>(Kt_b + sw_swa(j, col16 * 2)) = o0;
                *reinterpret_cast<uint4*>(Kt_b + sw_swa(j, col16 * 2 + 16)) = o1;
            }
            __syncthreads();

            uint4 v_raw[4];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int key = k0 + lj[it];
                v_raw[it] = (key <= k_hi) ? *reinterpret_cast<const uint4*>(v_head + (int64_t) lcell[it] * v_stride + lcol[it])
                                          : make_uint4(0u, 0u, 0u, 0u);
            }
            cell0 += kSwaBN;
            if (cell0 >= cap) cell0 -= cap;

            float s_reg[4][4] = {};
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                const int k_byte = (ds * kSwaSW + ks * 16) * 2 + b_col_off;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    unsigned b0, b1;
                    ldsm2(b0, b1, su(Kt_b + sw_swa(nt * 8 + b_row_off, k_byte)));
                    mma16816(s_reg[nt], qf[ks], b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                *reinterpret_cast<float2*>(sx_own + g * kSwaSxLd + nt * 8 + 2 * c) = make_float2(s_reg[nt][0], s_reg[nt][1]);
                *reinterpret_cast<float2*>(sx_own + (g + 8) * kSwaSxLd + nt * 8 + 2 * c) = make_float2(s_reg[nt][2], s_reg[nt][3]);
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = lj[it], col16 = lcol[it];
                const uint4 raw = v_raw[it];
                const __half2 h0 = fp8x2_to_h2((uint16_t) (raw.x & 0xFFFFu));
                const __half2 h1 = fp8x2_to_h2((uint16_t) (raw.x >> 16));
                const __half2 h2 = fp8x2_to_h2((uint16_t) (raw.y & 0xFFFFu));
                const __half2 h3 = fp8x2_to_h2((uint16_t) (raw.y >> 16));
                const __half2 h4 = fp8x2_to_h2((uint16_t) (raw.z & 0xFFFFu));
                const __half2 h5 = fp8x2_to_h2((uint16_t) (raw.z >> 16));
                const __half2 h6 = fp8x2_to_h2((uint16_t) (raw.w & 0xFFFFu));
                const __half2 h7 = fp8x2_to_h2((uint16_t) (raw.w >> 16));
                uint4 o0, o1;
                o0.x = *reinterpret_cast<const uint32_t*>(&h0); o0.y = *reinterpret_cast<const uint32_t*>(&h1);
                o0.z = *reinterpret_cast<const uint32_t*>(&h2); o0.w = *reinterpret_cast<const uint32_t*>(&h3);
                o1.x = *reinterpret_cast<const uint32_t*>(&h4); o1.y = *reinterpret_cast<const uint32_t*>(&h5);
                o1.z = *reinterpret_cast<const uint32_t*>(&h6); o1.w = *reinterpret_cast<const uint32_t*>(&h7);
                __half* vdst = Vt + (size_t) j * kSwaVLd + col16;
                *reinterpret_cast<uint4*>(vdst) = o0;
                *reinterpret_cast<uint4*>(vdst + 8) = o1;
            }
            __syncthreads();

            const int next_k0 = k0 + kSwaBN;
            if (next_k0 <= k_hi) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int c_idx = cell0 + lj[it];
                    if (c_idx >= cap) c_idx -= cap;
                    lcell[it] = c_idx;
                    const int key = next_k0 + lj[it];
                    k_raw[it] = (key <= k_hi) ? *reinterpret_cast<const uint4*>(k_head + (int64_t) c_idx * k_stride + lcol[it])
                                              : make_uint4(0u, 0u, 0u, 0u);
                }
            }

            float p[2][4][2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v[4][2];
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int off = (g + 8 * e) * kSwaSxLd + nt * 8 + 2 * c;
                    const float2 s0 = *reinterpret_cast<const float2*>(sx + off);
                    const float2 s1 = *reinterpret_cast<const float2*>(sx + 16 * kSwaSxLd + off);
                    const float2 s2 = *reinterpret_cast<const float2*>(sx + 32 * kSwaSxLd + off);
                    const float2 s3 = *reinterpret_cast<const float2*>(sx + 48 * kSwaSxLd + off);
                    const int key0 = k0 + nt * 8 + 2 * c;
                    const int key1 = key0 + 1;
                    const bool ok0 = rok[e] && (key0 >= rmin[e]) && (key0 <= rpos[e]);
                    const bool ok1 = rok[e] && (key1 >= rmin[e]) && (key1 <= rpos[e]);
                    v[nt][0] = ok0 ? (s0.x + s1.x + s2.x + s3.x) * kLog2e : -INFINITY;
                    v[nt][1] = ok1 ? (s0.y + s1.y + s2.y + s3.y) * kLog2e : -INFINITY;
                    mx = fmaxf(mx, fmaxf(v[nt][0], v[nt][1]));
                }
                mx = quad_max(mx);
                const float mn = fmaxf(rm[e], mx);
                const float corr = (rm[e] == -INFINITY || mn == -INFINITY) ? 0.0f : ex2_fast_swa(rm[e] - mn);
                float sum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    p[e][nt][0] = (v[nt][0] == -INFINITY) ? 0.0f : ex2_fast_swa(v[nt][0] - mn);
                    p[e][nt][1] = (v[nt][1] == -INFINITY) ? 0.0f : ex2_fast_swa(v[nt][1] - mn);
                    sum += p[e][nt][0] + p[e][nt][1];
                }
                rl[e] = fmaf(rl[e], corr, quad_sum(sum));
                rm[e] = mn;
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    acc[dt][2 * e] *= corr;
                    acc[dt][2 * e + 1] *= corr;
                }
            }

            const unsigned pa0[4] = {pack_h2(p[0][0][0], p[0][0][1]), pack_h2(p[1][0][0], p[1][0][1]),
                                     pack_h2(p[0][1][0], p[0][1][1]), pack_h2(p[1][1][0], p[1][1][1])};
            const unsigned pa1[4] = {pack_h2(p[0][2][0], p[0][2][1]), pack_h2(p[1][2][0], p[1][2][1]),
                                     pack_h2(p[0][3][0], p[0][3][1]), pack_h2(p[1][3][0], p[1][3][1])};
            const int v_row_off = (lane & 7) + ((lane >> 3) & 1) * 8;
            const int v_col_base = ds * kSwaSW + (lane >> 4) * 8;
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, Vt + (size_t) v_row_off * kSwaVLd + v_col_base + dt * 8);
                mma16816(acc[dt], pa0, b0, b1);
                mma16816(acc[dt + 1], pa0, b2, b3);
                ldsm_x4_t(b0, b1, b2, b3, Vt + (size_t) (16 + v_row_off) * kSwaVLd + v_col_base + dt * 8);
                mma16816(acc[dt], pa1, b0, b1);
                mma16816(acc[dt + 1], pa1, b2, b3);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (!rok[e]) continue;
        const float inv_l = rl[e] > 0.0f ? 1.0f / rl[e] : 0.0f;
        const size_t base = ((size_t) rrow[e] * sh.n_head + rhead[e]) * kSwaHD + ds * kSwaSW + 2 * c;
        if (a.act) {
            uint16_t* dst = static_cast<uint16_t*>(a.act) + base;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                dst[dt * 8] = bk::bf16_from_f32(acc[dt][2 * e] * inv_l);
                dst[dt * 8 + 1] = bk::bf16_from_f32(acc[dt][2 * e + 1] * inv_l);
            }
        } else {
            float* dst = a.out + base;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                *reinterpret_cast<float2*>(dst + dt * 8) = make_float2(acc[dt][2 * e] * inv_l, acc[dt][2 * e + 1] * inv_l);
            }
        }
    }
}

}  // namespace

void attn_decode_swa(const Attn& a, int rows, int n_segs, int max_seg_rows, void* stream) {
    if (rows <= 0) return;
    const LayerShape& sh = a.sh;
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if (sh.hd != kSwaHD || sh.one || sh.window <= 0 || a.kv_type != KvType::F8 || G < 1 || G > 16 || n_segs < 1) {
        attn_decode(a, rows, stream);
        return;
    }
    const int rows_per_tile = std::max(1, 16 / G);
    const int max_row_tiles = (std::max(1, max_seg_rows) + rows_per_tile - 1) / rows_per_tile;
    const dim3 grid((unsigned) n_segs, (unsigned) sh.n_kv, (unsigned) max_row_tiles);
    bk::launch_pdl(attn_decode_swa_f8_kernel, grid, dim3(kSwaThreads), kSwaSmem, (cudaStream_t) stream, a, rows, rows_per_tile);
    check("attn_decode_swa_f8");
}

void attn_decode_swa_cascade(const Attn& a, int rows, int n_segs, int max_seg_rows, const CascadePlan* plan_d,
                             int total_swa_tiles, void* stream) {
    if (rows <= 0) return;
    const LayerShape& sh = a.sh;
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if (!plan_d || total_swa_tiles <= 0 || sh.hd != kSwaHD || sh.one || sh.window <= 0 || a.kv_type != KvType::F8 ||
        G < 1 || G > 16 || n_segs < 1 || !a.scratch) {
        attn_decode_swa(a, rows, n_segs, max_seg_rows, stream);
        return;
    }
    const dim3 grid1((unsigned) total_swa_tiles, (unsigned) sh.n_kv, 1);
    bk::launch_pdl(attn_swa_cascade_prefix_kernel, grid1, dim3(kSwaThreads), kSwaSmem, (cudaStream_t) stream, a, plan_d,
                   total_swa_tiles);
    check("attn_swa_cascade_prefix");
    const int rows_per_tile = std::max(1, 16 / G);
    const int max_row_tiles = (std::max(1, max_seg_rows) + rows_per_tile - 1) / rows_per_tile;
    const dim3 grid2((unsigned) n_segs, (unsigned) sh.n_kv, (unsigned) max_row_tiles);
    bk::launch_pdl(attn_swa_cascade_tail_kernel, grid2, dim3(kSwaThreads), kSwaSmem, (cudaStream_t) stream, a, plan_d, rows,
                   rows_per_tile);
    check("attn_swa_cascade_tail");
}

}  // namespace basalt::models::gemma4
