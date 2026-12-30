// src/models/gemma4/kernels/attn_cascade.cu - Multi-Family Shared-Prefix Cascade Tensor-Core Decode Attention
// for Gemma-4 full-attention layers (HD=512, k_eq_v=true, KvType::F8) on NVIDIA Blackwell (sm_120).
//
// Hybrid FP16-QK + FP8-PV architecture (optimal accuracy + Blackwell Tensor-Core throughput):
//   - Phase 0 (once at VRAM root pin): derive_prefix_kv_cascade builds chunk-major FP16 K = rope(V * k_norm)
//     and pre-transposed key-permuted FP8 E4M3 Vt tiles (32 keys per chunk).
//   - Phase 1 (Cascade Prefix): BM=64 query rows x BN=32 keys, RG=4 x DS=4 = 16 warps (512 threads/CTA),
//     Q held 100% in registers (0 smem), double-overlapped cp.async of Kt (32 KiB) and Vt (16 KiB),
//     FP16 m16n8k16 for QK (exact unscaled attention logits), full-rate Blackwell FP8 m16n8k32 for PV!
//   - Phase 2 (Tail + Independent): exact FP16 MMA over [seg_prefix_keys .. pos] (grouped) or [0 .. pos] (independent).
//   - Phase 3 (Merge): combines prefix splits + tail splits in FP32 and outputs BF16 packed activations or FP32.
#include "attn_split.cuh"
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
#include <type_traits>

namespace basalt::models::gemma4 {
namespace {

namespace bk = basalt::kernels;

constexpr int kHD = 512;
constexpr int kPartStride = kHD + 4;     // 516 floats (FP32 independent path, 16-byte aligned)
constexpr int kHalfPartStride = 4 + kHD / 2; // 260 uint32_t (1040 B FP16 grouped path: 2x less HBM traffic!)
constexpr int kBM = kCascadeBM;          // 128 query rows per CTA (8 warps x 16 rows, kDS=1 full-D/warp -> 0 bar_sync!)
constexpr int kBN = 32;
constexpr int kRG = 8;
constexpr int kThreads = kRG * 32;       // 256 threads = 8 warps/SM, full D=512 per warp, exact 4-scale, STACK:0!
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gemma4 cascade ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su(p)));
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
// Full-rate Blackwell sm_120 INT8 Tensor-Core MMA (7-bit mantissa precision, 1 B/elem, m16n8k32.s32.s8.s8.s32).
__device__ __forceinline__ void mma_s8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Full-rate Blackwell sm_120 FP8 E4M3 x E4M3 -> FP16 MMA (2x tensor-core throughput vs FP32 acc on sm_120).
__device__ __forceinline__ void mma_e4m3_f16(unsigned& d0, unsigned& d1,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Single-instruction Blackwell hardware ex2 and FP32->FP8x2 PTX intrinsics (eliminates ~1000 scalar ALU ops/chunk).
__device__ __forceinline__ float ex2_fast(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ uint32_t cvt_e4m3x2(float lo, float hi) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return (uint32_t) r;
}
__device__ __forceinline__ uint32_t pack_i8x4(float a, float b, float c, float d) {
    const int32_t ia = max(-127, min(127, __float2int_rn(a)));
    const int32_t ib = max(-127, min(127, __float2int_rn(b)));
    const int32_t ic = max(-127, min(127, __float2int_rn(c)));
    const int32_t id = max(-127, min(127, __float2int_rn(d)));
    return ((uint32_t) (uint8_t) (int8_t) ia) |
           ((uint32_t) (uint8_t) (int8_t) ib << 8) |
           ((uint32_t) (uint8_t) (int8_t) ic << 16) |
           ((uint32_t) (uint8_t) (int8_t) id << 24);
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}
__device__ __forceinline__ void cp_wait_one() { asm volatile("cp.async.wait_group 1;\n" ::); }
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
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(su(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp16_fast(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(su(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

// 128-byte swizzle inside Kt[32][512 B] INT8 (preserves 16B alignment for cp.async and ldmatrix).
__device__ __forceinline__ int sw_k8(int row, int byte_col) {
    return row * kHD + (byte_col ^ ((row & 7) << 4));
}
// Zero-bank-conflict swizzle inside Vt[512][32 B] for ldmatrix.m8n8.x2 (preserves 16B alignment).
__device__ __forceinline__ int sw_v(int d, int byte_col) {
    return d * kBN + (byte_col ^ (((d >> 2) & 1) << 4));
}
// Key permutation matching register-direct m16n8k32 A-fragment layout for P without warp shuffles.
__device__ __forceinline__ int perm_k(int k) {
    return (k & ~15) | ((k & 6) << 1) | ((k & 8) >> 2) | (k & 1);
}

// ---- Phase 0: Pre-derive chunk-major INT8 K (with per-64-dim FP32 scales) + transposed FP8 Vt (ONCE at root pin) -----
__global__ void __launch_bounds__(256)
derive_prefix_kv_cascade_kernel(SegKv kv, const float* __restrict__ k_norm, RopeTab rope, int n_kv, int rot, bool f8,
                                uint8_t* __restrict__ k_i8, uint8_t* __restrict__ v_t_fp8) {
    __shared__ float wmax[16];
    constexpr int H = kHD / 2;
    const int key = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int i = (int) threadIdx.x;
    const int w = i >> 5;       // 0..7
    const int lane = i & 31;    // 0..31
    const int chunk = key >> 5;
    const int k_local = key & 31;
    const int kp = perm_k(k_local);

    const size_t off = (size_t) kv_elem(kv.cs, (int64_t) (key % (int) kv.cap), n_kv, h, kHD, f8 ? 1 : 2);
    float vx, vy;
    uint8_t vx_b, vy_b;
    if (f8) {
        vx_b = reinterpret_cast<const uint8_t*>(kv.k)[off + i];
        vy_b = reinterpret_cast<const uint8_t*>(kv.k)[off + i + H];
        vx = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&vx_b));
        vy = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&vy_b));
    } else {
        vx = __half2float(reinterpret_cast<const __half*>(kv.k)[off + i]);
        vy = __half2float(reinterpret_cast<const __half*>(kv.k)[off + i + H]);
        vx_b = (uint8_t) __nv_cvt_float_to_fp8(vx, __NV_SATFINITE, __NV_E4M3);
        vy_b = (uint8_t) __nv_cvt_float_to_fp8(vy, __NV_SATFINITE, __NV_E4M3);
    }

    uint8_t* vt_chunk = v_t_fp8 + ((size_t) chunk * n_kv + h) * (kHD * kBN);
    vt_chunk[(size_t) i * kBN + kp] = vx_b;
    vt_chunk[(size_t) (i + H) * kBN + kp] = vy_b;

    const float kx0 = vx * k_norm[i];
    const float ky0 = vy * k_norm[i + H];
    float kx = kx0, ky = ky0;
    if (i < rot) {
        const float2 p = reinterpret_cast<const float2*>(rope.hi)[(size_t) (key >> 8) * H + i];
        const float2 q = reinterpret_cast<const float2*>(rope.lo)[(size_t) (key & 255) * H + i];
        const float co = p.x * q.x - p.y * q.y;
        const float si = p.y * q.x + p.x * q.y;
        kx = kx0 * co - ky0 * si;
        ky = ky0 * co + kx0 * si;
    }
    const float mx = warp_max(fabsf(kx));
    const float my = warp_max(fabsf(ky));
    if (lane == 0) {
        wmax[w] = mx;
        wmax[8 + w] = my;
    }
    __syncthreads();
    // 2 scales per key aligned to partial-RoPE boundary (rot=128):
    //   grp 0 (rotated):   dims [0..127] U [256..383]  (warps 0..3 of x and y)
    //   grp 1 (unrotated): dims [128..255] U [384..511] (warps 4..7 of x and y)
    const int grp = i >> 7;   // 0 = rotated, 1 = unrotated
    const int bw = grp * 4;
    const float amax = fmaxf(
        fmaxf(fmaxf(wmax[bw], wmax[bw + 1]), fmaxf(wmax[bw + 2], wmax[bw + 3])),
        fmaxf(fmaxf(wmax[8 + bw], wmax[8 + bw + 1]), fmaxf(wmax[8 + bw + 2], wmax[8 + bw + 3])));
    const float sc = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;

    uint8_t* k_chunk = k_i8 + ((size_t) chunk * n_kv + h) * kCascadeKChunkBytes;
    int8_t* k_codes = reinterpret_cast<int8_t*>(k_chunk) + (size_t) k_local * kHD;
    float* k_scales = reinterpret_cast<float*>(k_chunk + (size_t) kBN * kHD);
    k_codes[i] = (int8_t) max(-127, min(127, __float2int_rn(kx * inv)));
    k_codes[i + H] = (int8_t) max(-127, min(127, __float2int_rn(ky * inv)));
    if ((i & 127) == 0) {
        // Layout [2 groups][32 keys] so Ksc reads in Phase 1 are vectorized float2 (LDS.64)!
        k_scales[(size_t) grp * kBN + k_local] = sc;
    }
}

// ---- Phase 1: Zero-Spill BM=128 Full-D/Warp (kDS=1) 4-Scale INT8-QK + FP8-PV Cascade Prefix Kernel (8 warps, STACK:0)
struct PrefixArgs {
    const float* q = nullptr;
    const CascadePlan* plan_d = nullptr;
    LayerShape sh;
    const uint8_t* k_i8[kMaxCascadeGroups] = {};
    const uint8_t* v_t_fp8[kMaxCascadeGroups] = {};
    int prefix_splits = 1;
    float* scratch = nullptr;
};

constexpr size_t kKtStageBytes = (size_t) kBN * kHD;                 // 16 KiB INT8 codes
constexpr size_t kKscStageBytes = (size_t) kBN * 2 * sizeof(float);  // 256 B FP32 2-group scales
constexpr size_t kVtStageBytes = (size_t) kHD * kBN;                 // 16 KiB FP8 Vt
constexpr size_t kQscBytes = (size_t) kBM * 4 * sizeof(float);       // 2 KiB per-128-dim Q scales
// Private per-thread score accumulator [kRG][16][32] FP32 (0 bank conflicts, 0 bar_sync, keeps REG<=255 STACK:0!).
constexpr size_t kSfSmBytes = (size_t) kRG * 16 * 32 * sizeof(float); // 16 KiB
constexpr size_t kCascadePrefixSmem =
    2 * kKtStageBytes +                                 // Kt[2][32][512] INT8 double-buffered  (32 KiB)
    2 * kKscStageBytes +                                // Ksc[2][32][4] FP32 double-buffered   (1 KiB)
    2 * kVtStageBytes +                                 // Vt[2][512][32] FP8 double-buffered   (32 KiB)
    kQscBytes +                                         // qsc[128][4] FP32                     (2 KiB)
    kSfSmBytes;                                         // sf_sm[8][16][32] FP32                (16 KiB) -> 83 KiB total!

__global__ void __launch_bounds__(kThreads, 1)
attn_cascade_prefix_i8_kernel(PrefixArgs a) {
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    uint8_t* Kt_base = sm;                                                    // 32 KiB
    uint8_t* Ksc_base = Kt_base + 2 * kKtStageBytes;                          // 1 KiB
    uint8_t* Vt_base = Ksc_base + 2 * kKscStageBytes;                         // 32 KiB
    float* qsc_sm = reinterpret_cast<float*>(Vt_base + 2 * kVtStageBytes);    // 2 KiB [128][4]
    float* sf_sm = qsc_sm + kBM * 4;                                          // 16 KiB [8][16][32]

    const CascadePlan& plan = *a.plan_d;
    const int tile_idx = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int s = (int) blockIdx.z;
    if (tile_idx >= plan.total_tiles) return;

    const CascadeTile ct = plan.tiles[tile_idx];
    const CascadeGroup& grp = plan.groups[ct.group_id];
    const int G = a.sh.n_head / a.sh.n_kv;
    const int M = grp.n_rows * G;
    const int m0 = (int) ct.tile_in_group * kBM;
    if (m0 >= M) return;

    const int tid = (int) threadIdx.x;
    const int rg = tid >> 5;     // 0..7 (each warp owns 16 rows x full D=512!)
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int c = lane & 3;      // 0..3

    // Load & symmetrically INT8-quantize Q across 2 groups aligned to partial-RoPE boundary:
    //   grp 0 (rotated):   [0..127] U [256..383]  (ks = 0..3, 8..11)
    //   grp 1 (unrotated): [128..255] U [384..511] (ks = 4..7, 12..15)
    constexpr int KS = kHD / 32;   // 16
    constexpr int NT = kHD / 8;    // 64
    unsigned qf[KS][4];
    {
        const int base_m = m0 + rg * 16;
        const int m_lo = base_m + g;
        const int m_hi = base_m + g + 8;
        const bool ok_lo = m_lo < M;
        const bool ok_hi = m_hi < M;
        const float* qp_lo = ok_lo ? (a.q + ((size_t) plan.row_ids[grp.row_start + m_lo / G] * a.sh.n_head + kvh * G + (m_lo % G)) * kHD) : nullptr;
        const float* qp_hi = ok_hi ? (a.q + ((size_t) plan.row_ids[grp.row_start + m_hi / G] * a.sh.n_head + kvh * G + (m_hi % G)) * kHD) : nullptr;
#pragma unroll
        for (int pg = 0; pg < 2; ++pg) {
            float am_lo = 0.0f, am_hi = 0.0f;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int blk = half * 2 + pg;   // pg=0 -> blk 0,2; pg=1 -> blk 1,3
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int d0 = blk * 128 + ks * 32 + 4 * c;
                    const int d1 = d0 + 16;
                    if (ok_lo) {
                        const float4 a0 = *reinterpret_cast<const float4*>(qp_lo + d0);
                        const float4 a1 = *reinterpret_cast<const float4*>(qp_lo + d1);
                        am_lo = fmaxf(am_lo, fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
                                                   fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w)))));
                    }
                    if (ok_hi) {
                        const float4 b0 = *reinterpret_cast<const float4*>(qp_hi + d0);
                        const float4 b1 = *reinterpret_cast<const float4*>(qp_hi + d1);
                        am_hi = fmaxf(am_hi, fmaxf(fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w))),
                                                   fmaxf(fmaxf(fabsf(b1.x), fabsf(b1.y)), fmaxf(fabsf(b1.z), fabsf(b1.w)))));
                    }
                }
            }
            am_lo = quad_max(am_lo);
            am_hi = quad_max(am_hi);
            if (c == 0) {
                qsc_sm[(rg * 16 + g) * 4 + pg] = am_lo * (kLog2e / 127.0f);
                qsc_sm[(rg * 16 + g + 8) * 4 + pg] = am_hi * (kLog2e / 127.0f);
            }
            const float inv_lo = am_lo > 0.0f ? (127.0f / am_lo) : 0.0f;
            const float inv_hi = am_hi > 0.0f ? (127.0f / am_hi) : 0.0f;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int blk = half * 2 + pg;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int d0 = blk * 128 + ks * 32 + 4 * c;
                    const int d1 = d0 + 16;
                    const float4 a0 = ok_lo ? *reinterpret_cast<const float4*>(qp_lo + d0) : make_float4(0.f, 0.f, 0.f, 0.f);
                    const float4 a1 = ok_lo ? *reinterpret_cast<const float4*>(qp_lo + d1) : make_float4(0.f, 0.f, 0.f, 0.f);
                    const float4 b0 = ok_hi ? *reinterpret_cast<const float4*>(qp_hi + d0) : make_float4(0.f, 0.f, 0.f, 0.f);
                    const float4 b1 = ok_hi ? *reinterpret_cast<const float4*>(qp_hi + d1) : make_float4(0.f, 0.f, 0.f, 0.f);
                    qf[blk * 4 + ks][0] = pack_i8x4(a0.x * inv_lo, a0.y * inv_lo, a0.z * inv_lo, a0.w * inv_lo);
                    qf[blk * 4 + ks][1] = pack_i8x4(b0.x * inv_hi, b0.y * inv_hi, b0.z * inv_hi, b0.w * inv_hi);
                    qf[blk * 4 + ks][2] = pack_i8x4(a1.x * inv_lo, a1.y * inv_lo, a1.z * inv_lo, a1.w * inv_lo);
                    qf[blk * 4 + ks][3] = pack_i8x4(b1.x * inv_hi, b1.y * inv_hi, b1.z * inv_hi, b1.w * inv_hi);
                }
            }
        }
    }

    const int prefix_chunks = grp.prefix_keys >> 5;   // BN = 32
    const uint8_t* k_base = a.k_i8[ct.group_id];
    const uint8_t* v_base = a.v_t_fp8[ct.group_id];
    const int n_kv = a.sh.n_kv;

    const auto stage_kv = [&](int chunk, int buf) {
        uint8_t* Kt_dst = Kt_base + (size_t) buf * kKtStageBytes;
        uint8_t* Ksc_dst = Ksc_base + (size_t) buf * kKscStageBytes;
        uint8_t* Vt_dst = Vt_base + (size_t) buf * kVtStageBytes;
        const uint8_t* src_k = k_base + ((size_t) chunk * n_kv + kvh) * kCascadeKChunkBytes;
        const uint8_t* src_v = v_base + ((size_t) chunk * n_kv + kvh) * kVtStageBytes;
        constexpr int kLoadIters = 1024 / kThreads;
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int idx = tid + it * kThreads;
            const int j = idx >> 5;           // 0..31
            const int bc = (idx & 31) << 4;   // 0..496 step 16
            cp16_fast(Kt_dst + sw_k8(j, bc), src_k + (size_t) j * kHD + bc);
        }
        if (tid < 16) {
            cp16_fast(Ksc_dst + tid * 16, src_k + kKtStageBytes + tid * 16);
        }
#pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int idx = tid + it * kThreads;
            const int d = idx >> 1;           // 0..511
            const int bc = (idx & 1) << 4;    // 0 or 16
            cp16_fast(Vt_dst + sw_v(d, bc), src_v + (size_t) d * kBN + bc);
        }
        cp_commit();
    };

    unsigned acc[NT][2];
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) acc[dt][0] = acc[dt][1] = 0u;
    float rm_lo = -INFINITY, rm_hi = -INFINITY, rl_lo = 0.0f, rl_hi = 0.0f;

    const int b4_row = (lane & 7) + ((lane >> 4) << 3);
    const int b4_col = ((lane >> 3) & 1) << 4;
    float4* sf_own = reinterpret_cast<float4*>(sf_sm) + (size_t) rg * 4 * 32 + lane;

    if (s < prefix_chunks) stage_kv(s, 0);

    int iter = 0;
    for (int chunk = s; chunk < prefix_chunks; chunk += a.prefix_splits, ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        // 1. Immediately kick off next chunk's K+V into `nxt` buffer while processing `cur` (100% overlap!).
        if (chunk + a.prefix_splits < prefix_chunks) {
            stage_kv(chunk + a.prefix_splits, nxt);
            cp_wait_one();
        } else {
            cp_wait_all();
        }
        __syncthreads();

        const uint8_t* Kt_cur = Kt_base + (size_t) cur * kKtStageBytes;
        const float* Ksc_cur = reinterpret_cast<const float*>(Ksc_base + (size_t) cur * kKscStageBytes);
        const uint8_t* Vt_cur = Vt_base + (size_t) cur * kVtStageBytes;

        // 2. Full-D (kDS=1) 2-group partial-RoPE INT8 QK GEMM: only 1 STS.128 + 1 LDS.128 pass!
        {
            int s_i32[4][4] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int blk = half * 2;   // blk 0 & blk 2 (rotated dims)
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int k_byte = blk * 128 + ks * 32 + b4_col;
                    unsigned b0, b1, b2, b3;
                    ldsm4(b0, b1, b2, b3, su(Kt_cur + sw_k8(b4_row, k_byte)));
                    mma_s8(s_i32[0], qf[blk * 4 + ks], b0, b1);
                    mma_s8(s_i32[1], qf[blk * 4 + ks], b2, b3);
                    ldsm4(b0, b1, b2, b3, su(Kt_cur + sw_k8(16 + b4_row, k_byte)));
                    mma_s8(s_i32[2], qf[blk * 4 + ks], b0, b1);
                    mma_s8(s_i32[3], qf[blk * 4 + ks], b2, b3);
                }
            }
            const float qsl0 = qsc_sm[(rg * 16 + g) * 4 + 0];
            const float qsh0 = qsc_sm[(rg * 16 + g + 8) * 4 + 0];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float2 ks2 = *reinterpret_cast<const float2*>(Ksc_cur + nt * 8 + 2 * c);
                sf_own[nt * 32] = make_float4((float) s_i32[nt][0] * (qsl0 * ks2.x),
                                              (float) s_i32[nt][1] * (qsl0 * ks2.y),
                                              (float) s_i32[nt][2] * (qsh0 * ks2.x),
                                              (float) s_i32[nt][3] * (qsh0 * ks2.y));
            }
        }
        int s_i32[4][4] = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int blk = half * 2 + 1;   // blk 1 & blk 3 (unrotated dims)
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_byte = blk * 128 + ks * 32 + b4_col;
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3, su(Kt_cur + sw_k8(b4_row, k_byte)));
                mma_s8(s_i32[0], qf[blk * 4 + ks], b0, b1);
                mma_s8(s_i32[1], qf[blk * 4 + ks], b2, b3);
                ldsm4(b0, b1, b2, b3, su(Kt_cur + sw_k8(16 + b4_row, k_byte)));
                mma_s8(s_i32[2], qf[blk * 4 + ks], b0, b1);
                mma_s8(s_i32[3], qf[blk * 4 + ks], b2, b3);
            }
        }
        const float qsl1 = qsc_sm[(rg * 16 + g) * 4 + 1];
        const float qsh1 = qsc_sm[(rg * 16 + g + 8) * 4 + 1];
        const float* ksc1 = Ksc_cur + kBN;
        const float2 ks0 = *reinterpret_cast<const float2*>(ksc1 + 2 * c);
        const float2 ks1 = *reinterpret_cast<const float2*>(ksc1 + 8 + 2 * c);
        const float2 ks2 = *reinterpret_cast<const float2*>(ksc1 + 16 + 2 * c);
        const float2 ks3 = *reinterpret_cast<const float2*>(ksc1 + 24 + 2 * c);
        const float4 p0 = sf_own[0 * 32], p1 = sf_own[1 * 32], p2 = sf_own[2 * 32], p3 = sf_own[3 * 32];
        const float v00 = fmaf((float) s_i32[0][0], qsl1 * ks0.x, p0.x);
        const float v01 = fmaf((float) s_i32[0][1], qsl1 * ks0.y, p0.y);
        const float v10 = fmaf((float) s_i32[0][2], qsh1 * ks0.x, p0.z);
        const float v11 = fmaf((float) s_i32[0][3], qsh1 * ks0.y, p0.w);
        const float v20 = fmaf((float) s_i32[1][0], qsl1 * ks1.x, p1.x);
        const float v21 = fmaf((float) s_i32[1][1], qsl1 * ks1.y, p1.y);
        const float v30 = fmaf((float) s_i32[1][2], qsh1 * ks1.x, p1.z);
        const float v31 = fmaf((float) s_i32[1][3], qsh1 * ks1.y, p1.w);
        const float v40 = fmaf((float) s_i32[2][0], qsl1 * ks2.x, p2.x);
        const float v41 = fmaf((float) s_i32[2][1], qsl1 * ks2.y, p2.y);
        const float v50 = fmaf((float) s_i32[2][2], qsh1 * ks2.x, p2.z);
        const float v51 = fmaf((float) s_i32[2][3], qsh1 * ks2.y, p2.w);
        const float v60 = fmaf((float) s_i32[3][0], qsl1 * ks3.x, p3.x);
        const float v61 = fmaf((float) s_i32[3][1], qsl1 * ks3.y, p3.y);
        const float v70 = fmaf((float) s_i32[3][2], qsh1 * ks3.x, p3.z);
        const float v71 = fmaf((float) s_i32[3][3], qsh1 * ks3.y, p3.w);

        // 3. Register-direct Online Softmax (4x fewer SFU/ALU ops than kDS=4, 0 bar_sync!).
        float mx_lo = fmaxf(fmaxf(fmaxf(v00, v01), fmaxf(v20, v21)), fmaxf(fmaxf(v40, v41), fmaxf(v60, v61)));
        float mx_hi = fmaxf(fmaxf(fmaxf(v10, v11), fmaxf(v30, v31)), fmaxf(fmaxf(v50, v51), fmaxf(v70, v71)));
        mx_lo = quad_max(mx_lo);
        mx_hi = quad_max(mx_hi);

        const bool upd_lo = mx_lo > rm_lo;
        const bool upd_hi = mx_hi > rm_hi;
        const bool shrink_lo = !upd_lo && (rl_lo > 32.0f);
        const bool shrink_hi = !upd_hi && (rl_hi > 32.0f);
        const float mn_lo = upd_lo ? mx_lo : (shrink_lo ? (rm_lo + 2.0f) : rm_lo);
        const float mn_hi = upd_hi ? mx_hi : (shrink_hi ? (rm_hi + 2.0f) : rm_hi);

        const float sh_lo = mn_lo - 3.0f;
        const float sh_hi = mn_hi - 3.0f;
        const float p00 = ex2_fast(v00 - sh_lo), p01 = ex2_fast(v01 - sh_lo);
        const float p10 = ex2_fast(v10 - sh_hi), p11 = ex2_fast(v11 - sh_hi);
        const float p20 = ex2_fast(v20 - sh_lo), p21 = ex2_fast(v21 - sh_lo);
        const float p30 = ex2_fast(v30 - sh_hi), p31 = ex2_fast(v31 - sh_hi);
        const float p40 = ex2_fast(v40 - sh_lo), p41 = ex2_fast(v41 - sh_lo);
        const float p50 = ex2_fast(v50 - sh_hi), p51 = ex2_fast(v51 - sh_hi);
        const float p60 = ex2_fast(v60 - sh_lo), p61 = ex2_fast(v61 - sh_lo);
        const float p70 = ex2_fast(v70 - sh_hi), p71 = ex2_fast(v71 - sh_hi);

        const float l_lo = quad_sum(p00 + p01 + p20 + p21 + p40 + p41 + p60 + p61) * 0.125f;
        const float l_hi = quad_sum(p10 + p11 + p30 + p31 + p50 + p51 + p70 + p71) * 0.125f;

        if (__any_sync(0xffffffffu, upd_lo || shrink_lo)) {
            const float corr_lo = !(upd_lo || shrink_lo) ? 1.0f : ((rm_lo == -INFINITY) ? 0.0f : ex2_fast(rm_lo - mn_lo));
            rl_lo = fmaf(rl_lo, corr_lo, l_lo);
            rm_lo = mn_lo;
            const __half2 hc = __float2half2_rn(corr_lo);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&acc[dt][0]), hc);
                acc[dt][0] = *reinterpret_cast<const unsigned*>(&h);
            }
        } else {
            rl_lo += l_lo;
        }
        if (__any_sync(0xffffffffu, upd_hi || shrink_hi)) {
            const float corr_hi = !(upd_hi || shrink_hi) ? 1.0f : ((rm_hi == -INFINITY) ? 0.0f : ex2_fast(rm_hi - mn_hi));
            rl_hi = fmaf(rl_hi, corr_hi, l_hi);
            rm_hi = mn_hi;
            const __half2 hc = __float2half2_rn(corr_hi);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&acc[dt][1]), hc);
                acc[dt][1] = *reinterpret_cast<const unsigned*>(&h);
            }
        } else {
            rl_hi += l_hi;
        }

        const uint32_t pa0 = cvt_e4m3x2(p00, p01) | (cvt_e4m3x2(p20, p21) << 16);
        const uint32_t pa1 = cvt_e4m3x2(p10, p11) | (cvt_e4m3x2(p30, p31) << 16);
        const uint32_t pa2 = cvt_e4m3x2(p40, p41) | (cvt_e4m3x2(p60, p61) << 16);
        const uint32_t pa3 = cvt_e4m3x2(p50, p51) | (cvt_e4m3x2(p70, p71) << 16);

        // 4. Full-D Shared-Vt PV GEMM: 32 x ldsm4 -> 64 x FP8 m16n8k32.f16 MMAs straight-line!
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            ldsm4(b0, b1, b2, b3, su(Vt_cur + sw_v(dt * 8 + b4_row, b4_col)));
            mma_e4m3_f16(acc[dt][0], acc[dt][1], pa0, pa1, pa2, pa3, b0, b1);
            mma_e4m3_f16(acc[dt + 1][0], acc[dt + 1][1], pa0, pa1, pa2, pa3, b2, b3);
        }
        __syncthreads();
    }

    // 5. Store normalized split-K partial (m, l, O / L) as FP16 into a.scratch slot `s` (immune to FP16 overflow at any length!).
    const int base_m = m0 + rg * 16;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int m = base_m + g + 8 * e;
        if (m >= M) continue;
        const int rr = (int) plan.row_ids[grp.row_start + m / G];
        const int rh = kvh * G + (m % G);
        const float rm_v = (e == 0) ? rm_lo : rm_hi;
        const float rl_v = (e == 0) ? rl_lo : rl_hi;
        const bool valid = (rm_v != -INFINITY) && (rl_v > 0.0f);
        const float inv_l8 = valid ? (0.125f / rl_v) : 0.0f;
        uint32_t* out_u = reinterpret_cast<uint32_t*>(a.scratch) +
                          ((size_t) rr * a.sh.n_head + rh) * kMaxChunks * kPartStride + (size_t) s * kHalfPartStride;
        if (c == 0) {
            reinterpret_cast<float*>(out_u)[0] = valid ? rm_v * kLn2 : -INFINITY;
            reinterpret_cast<float*>(out_u)[1] = valid ? rl_v : 0.0f;
        }
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            if (valid) {
                const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&acc[dt][e]));
                out_u[4 + dt * 4 + c] = pack_h2(fv.x * inv_l8, fv.y * inv_l8);
            } else {
                out_u[4 + dt * 4 + c] = 0u;
            }
        }
    }
}

// ---- Phase 2: Tail + Independent Segment Kernel (HD=512, k_eq_v=true, exact FP16 MMA matching attn_mma.cu) -----------
struct TailArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    const float* k_norm = nullptr;
    RopeTab rope;
    LayerShape sh;
    KvType kv_type = KvType::F8;
    KvSegs kv;
    const CascadePlan* plan_d = nullptr;
    int prefix_splits = 0;
    int tail_splits = 1;
    float* out = nullptr;
};

__device__ __forceinline__ Split tail_split_of(int pos, int spk, int max_chunks) {
    Split s;
    s.lo = spk;
    s.n = pos - spk + 1;
    if (s.n <= 0) {
        s.len = kMinChunk;
        s.chunks = 0;
        return s;
    }
    const int64_t len = (s.n + max_chunks - 1) / max_chunks;
    s.len = len < kMinChunk ? kMinChunk : (len + 31) / 32 * 32;
    s.chunks = (int) ((s.n + s.len - 1) / s.len);
    return s;
}

constexpr int kTailKeys = 16;
constexpr int kTailDS = 4;
constexpr int kTailSW = kHD / kTailDS;   // 128
constexpr int kTailThreads = kTailDS * 32;
constexpr int kTailLd = kHD + 8;
constexpr int kTailSLd = kTailKeys + 4;

// ---- Phase 2a: Double-Buffered Templated Segment-Batched Cascade Tail Kernel (kPairs = 1, 2, 3 -> 2/4/6 rows/CTA) ----
constexpr int kTailHSLd = kTailKeys / 2;   // 8 uint32_t (__half2) per row = 32 B/row -> Sx = 4*16*32 = 2 KiB!

template <int kPairs>
constexpr size_t seg_tail_smem_bytes() {
    constexpr int kQLd = (kPairs == 3) ? kHD : kTailLd;
    return 2 * (size_t) kTailKeys * kHD +                     // raw[2][16][512] FP8 double-buffered (16 KiB)
           (size_t) kTailKeys * kTailLd * 2 +                 // Kt[16][520] FP16 (16.6 KiB)
           (size_t) kTailKeys * kTailLd * 2 +                 // Vt[16][520] FP16 (16.6 KiB)
           (size_t) kPairs * 16 * kQLd * 2 +                  // Q_h[kPairs][16][kQLd] FP16 (16.6 / 33.3 / 49.2 KiB)
           (size_t) kTailDS * 16 * kTailHSLd * 4;             // Sx[4][16][8] uint32_t (__half2, 2 KiB) -> <= 98.5 KiB!
}

template <int kPairs, bool kG16 = false>
__global__ void __launch_bounds__(kTailThreads, 1)
attn_cascade_seg_tail_kernel(TailArgs a, int rows, int n_segs, int max_seg_chunks) {
    constexpr int kSegRows = kG16 ? kPairs : kPairs * 2;
    constexpr int kQLd = (kPairs == 3) ? kHD : kTailLd;
    constexpr int KS = kTailSW / 16, NT = kTailSW / 8;
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const int ch = (int) blockIdx.x;
    const int seg = (int) blockIdx.y / max_seg_chunks;
    const int rb = ((int) blockIdx.y % max_seg_chunks) * kSegRows;
    const int h = (int) blockIdx.z;
    if (seg >= n_segs) return;

    const bk::WindowSegs& at = a.kv.at_d ? *a.kv.at_d : a.kv.at;
    const SegKv* ctab = a.kv.c_d ? a.kv.c_d : a.kv.c;
    const int row0 = at.n > 0 ? at.row0[seg] : 0;
    const int row1 = at.n > 0 ? at.row0[seg + 1] : rows;
    const int r_base = row0 + rb;
    if (r_base >= row1) return;
    const int spk = a.plan_d->seg_prefix_keys[seg];
    if (spk <= 0) return;

    const int seg_max_pos = a.pos[row1 - 1];
    const Split sp = tail_split_of(seg_max_pos, spk, a.tail_splits);
    if (ch >= sp.chunks) return;

    const int kmin = (int) (sp.lo + ch * sp.len);
    const int kmax_seg = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
    const SegKv cache = ctab[seg];
    const int nr_blk = min(kSegRows, row1 - r_base);
    const int n_pairs = kG16 ? nr_blk : ((nr_blk + 1) >> 1);

    constexpr size_t kRawStage = (size_t) kTailKeys * kHD;
    uint8_t* raw = sm;
    __half* Kt = reinterpret_cast<__half*>(raw + 2 * kRawStage);
    __half* Vt = Kt + kTailKeys * kTailLd;
    __half* Q_h = Vt + kTailKeys * kTailLd;
    uint32_t* Sx_u = reinterpret_cast<uint32_t*>(Q_h + (size_t) kPairs * 16 * kQLd);

    const int tid = (int) threadIdx.x, lane = tid & 31, ds = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const bool g_ok = kG16 ? true : (g < G);

    // Stage all nr_blk rows' queries as FP16 into Q_h[p][0..15][kQLd] ONCE!
    // When kG16=false (G<=8, e.g. 26B): e=0..1 packs 2 rows x G heads; when kG16=true (12B, G=16): 1 row x 16 heads.
    for (int p = 0; p < n_pairs; ++p) {
        __half* Qp = Q_h + (size_t) p * 16 * kQLd;
        for (int e = 0; e < 2; ++e) {
            const int r = kG16 ? (r_base + p) : (r_base + 2 * p + e);
            const int gh_base = kG16 ? (e * 8) : 0;
            const bool rok = (r < row1);
            for (int it = tid; it < 8 * (kHD / 2); it += kTailThreads) {
                const int gh = it / (kHD / 2);
                const int d = (it - gh * (kHD / 2)) * 2;
                __half2 hv = __floats2half2_rn(0.f, 0.f);
                if (rok && (gh_base + gh) < G) {
                    const float2 v = *reinterpret_cast<const float2*>(
                        a.q + ((size_t) r * sh.n_head + (h * G + gh_base + gh)) * kHD + d);
                    hv = __floats2half2_rn(v.x, v.y);
                }
                *reinterpret_cast<__half2*>(Qp + (e * 8 + gh) * kQLd + d) = hv;
            }
        }
    }
    __syncthreads();

    int r_pos[kPairs][2];
#pragma unroll
    for (int p = 0; p < kPairs; ++p)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int r = kG16 ? (r_base + p) : (r_base + 2 * p + e);
            r_pos[p][e] = (r < row1) ? a.pos[r] : -1;
        }

    float o[kPairs][NT][4];
    float m[kPairs][2], l[kPairs][2];
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        m[p][0] = m[p][1] = -INFINITY;
        l[p][0] = l[p][1] = 0.f;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) o[p][dt][0] = o[p][dt][1] = o[p][dt][2] = o[p][dt][3] = 0.f;
    }

    uint32_t* sx_own = Sx_u + (size_t) ds * 16 * kTailHSLd;
    const int t0 = kmin / kTailKeys, t1 = kmax_seg / kTailKeys;

    const auto stage_raw = [&](int tile, int buf) {
        constexpr int per_row = kHD / 16;   // 32
        constexpr int n_cp = kTailKeys * per_row;
        uint8_t* dst = raw + (size_t) buf * kRawStage;
        for (int i = tid; i < n_cp; i += kTailThreads) {
            const int j = i / per_row, c0 = i - j * per_row;
            const int key = tile * kTailKeys + j;
            const bool ok = key >= kmin && key <= kmax_seg;
            const uint8_t* src = static_cast<const uint8_t*>(cache.k) +
                                 kv_elem(cache.cs, ok ? (int64_t) (key % (int) cache.cap) : 0, sh.n_kv, h, kHD, 1) + 16 * c0;
            cp16(dst + j * kHD + 16 * c0, src, ok);
        }
        cp_commit();
    };

    stage_raw(t0, 0);
    for (int tile = t0; tile <= t1; ++tile) {
        const int cur = (tile - t0) & 1;
        // 1. Overlap next tile's HBM cp.async with convert + QK + softmax + PV of current tile!
        if (tile < t1) {
            stage_raw(tile + 1, cur ^ 1);
            cp_wait_one();
        } else {
            cp_wait_all();
        }
        __syncthreads();

        // 2. Convert FP8 -> Vt + k_norm + RoPE -> Kt ONCE for all rows of this segment (vectorized k_norm loads)!
        constexpr int H = kHD / 2;
        const uint8_t* rv = raw + (size_t) cur * kRawStage;
        for (int it = tid; it < kTailKeys * (kHD / 4); it += kTailThreads) {
            const int j = it / (kHD / 4), i = (it - j * (kHD / 4)) * 2;
            const __nv_fp8_e4m3* row = reinterpret_cast<const __nv_fp8_e4m3*>(rv + j * kHD);
            const float x0 = float(row[i]), x1 = float(row[i + 1]);
            const float y0 = float(row[i + H]), y1 = float(row[i + H + 1]);
            *reinterpret_cast<__half2*>(Vt + j * kTailLd + i) = __floats2half2_rn(x0, x1);
            *reinterpret_cast<__half2*>(Vt + j * kTailLd + i + H) = __floats2half2_rn(y0, y1);
            const int kp = tile * kTailKeys + j;
            const float2* lo = reinterpret_cast<const float2*>(a.rope.lo) + (size_t) (kp & 255) * H;
            const float2* hi = reinterpret_cast<const float2*>(a.rope.hi) + (size_t) (kp >> 8) * H;
            const float2 knx = *reinterpret_cast<const float2*>(a.k_norm + i);
            const float2 kny = *reinterpret_cast<const float2*>(a.k_norm + i + H);
            float kx0 = x0 * knx.x, ky0 = y0 * kny.x;
            float kx1 = x1 * knx.y, ky1 = y1 * kny.y;
            if (i < sh.rot) {
                const float2 p0 = hi[i], q0 = lo[i];
                const float co0 = p0.x * q0.x - p0.y * q0.y, si0 = p0.y * q0.x + p0.x * q0.y;
                const float rx0 = kx0 * co0 - ky0 * si0;
                ky0 = ky0 * co0 + kx0 * si0;
                kx0 = rx0;
            }
            if (i + 1 < sh.rot) {
                const float2 p1 = hi[i + 1], q1 = lo[i + 1];
                const float co1 = p1.x * q1.x - p1.y * q1.y, si1 = p1.y * q1.x + p1.x * q1.y;
                const float rx1 = kx1 * co1 - ky1 * si1;
                ky1 = ky1 * co1 + kx1 * si1;
                kx1 = rx1;
            }
            *reinterpret_cast<__half2*>(Kt + j * kTailLd + i) = __floats2half2_rn(kx0, kx1);
            *reinterpret_cast<__half2*>(Kt + j * kTailLd + i + H) = __floats2half2_rn(ky0, ky1);
        }
        __syncthreads();

        // 3. Compile-time unrolled pair loop (o[p] 100% in registers, STACK:0!) with compact __half2 Sx reduction!
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            if (p >= n_pairs) break;
            const __half* Qp = Q_h + (size_t) p * 16 * kQLd;
            float s[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                ldsm_x4(a0, a1, a2, a3, Qp + (lane & 15) * kQLd + ds * kTailSW + ks * 16 + (lane >> 4) * 8);
                ldsm_x4(b0, b1, b2, b3, Kt + ((lane & 7) + ((lane >> 4) << 3)) * kTailLd + ds * kTailSW + ks * 16 + ((lane >> 3) & 1) * 8);
                const unsigned qa[4] = {a0, a1, a2, a3};
                mma16816(s[0], qa, b0, b1);
                mma16816(s[1], qa, b2, b3);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sx_own[g * kTailHSLd + nt * 4 + t] = pack_h2(s[nt][0], s[nt][1]);
                sx_own[(g + 8) * kTailHSLd + nt * 4 + t] = pack_h2(s[nt][2], s[nt][3]);
            }
            __syncthreads();

            float pv[2][2][2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int kmax_r = min(kmax_seg, r_pos[p][e]);
                float v[2][2], mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int off = (g + 8 * e) * kTailHSLd + nt * 4 + t;
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&Sx_u[off]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&Sx_u[16 * kTailHSLd + off]));
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&Sx_u[32 * kTailHSLd + off]));
                    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&Sx_u[48 * kTailHSLd + off]));
                    const float sx_x = (f0.x + f1.x) + (f2.x + f3.x);
                    const float sx_y = (f0.y + f1.y) + (f2.y + f3.y);
                    const int key0 = tile * kTailKeys + nt * 8 + 2 * t;
                    v[nt][0] = (key0 >= kmin && key0 <= kmax_r) ? sx_x * kLog2e : -INFINITY;
                    v[nt][1] = (key0 + 1 >= kmin && key0 + 1 <= kmax_r) ? sx_y * kLog2e : -INFINITY;
                    mx = fmaxf(mx, fmaxf(v[nt][0], v[nt][1]));
                }
                mx = quad_max(mx);
                const float mn = fmaxf(m[p][e], mx);
                const float corr = (m[p][e] == -INFINITY || mn == -INFINITY) ? 0.f : ex2_fast(m[p][e] - mn);
                float sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int c0 = 0; c0 < 2; ++c0) {
                        pv[e][nt][c0] = v[nt][c0] == -INFINITY ? 0.f : ex2_fast(v[nt][c0] - mn);
                        sum += pv[e][nt][c0];
                    }
                l[p][e] = l[p][e] * corr + sum;
                m[p][e] = mn;
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    o[p][dt][2 * e] *= corr;
                    o[p][dt][2 * e + 1] *= corr;
                }
            }
            const unsigned pa[4] = {pack_h2(pv[0][0][0], pv[0][0][1]), pack_h2(pv[1][0][0], pv[1][0][1]),
                                    pack_h2(pv[0][1][0], pv[0][1][1]), pack_h2(pv[1][1][0], pv[1][1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, Vt + ((lane & 7) + ((lane >> 3) & 1) * 8) * kTailLd + ds * kTailSW + dt * 8 + (lane >> 4) * 8);
                mma16816(o[p][dt], pa, b0, b1);
                mma16816(o[p][dt + 1], pa, b2, b3);
            }
            if (p + 1 < n_pairs) __syncthreads();
        }
        __syncthreads();
    }

    const int slot_off = a.prefix_splits;
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        if (p >= n_pairs) break;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float L = quad_sum(l[p][e]);
            const int r = kG16 ? (r_base + p) : (r_base + 2 * p + e);
            const int gh = kG16 ? (e * 8 + g) : g;
            if (r >= row1 || !g_ok) continue;
            const bool valid = (m[p][e] != -INFINITY) && (L > 0.f);
            const float inv_l = valid ? (1.0f / L) : 0.f;
            uint32_t* out_u = reinterpret_cast<uint32_t*>(a.out) +
                              ((size_t) r * sh.n_head + (h * G + gh)) * kMaxChunks * kPartStride +
                              (size_t) (slot_off + ch) * kHalfPartStride;
            if (ds == 0 && t == 0) {
                reinterpret_cast<float*>(out_u)[0] = valid ? m[p][e] * kLn2 : -INFINITY;
                reinterpret_cast<float*>(out_u)[1] = valid ? L : 0.f;
            }
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                out_u[4 + (ds * kTailSW) / 2 + dt * 4 + t] =
                    valid ? pack_h2(o[p][dt][2 * e] * inv_l, o[p][dt][2 * e + 1] * inv_l) : 0u;
            }
        }
    }
}

__global__ void __launch_bounds__(kTailThreads, 1)
attn_cascade_tail_kernel(TailArgs a, int rows, bool skip_grouped) {
    constexpr int KS = kTailSW / 16, NT = kTailSW / 8;
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const bool f8 = a.kv_type == KvType::F8;
    const int eb = f8 ? 1 : 2;
    const int raw_row = kHD * eb;
    const int raw_stage = kTailKeys * raw_row;
    uint8_t* raw = sm;
    __half* Kt = reinterpret_cast<__half*>(sm + 2 * raw_stage);
    __half* Vt = Kt + kTailKeys * kTailLd;
    __half* Kl = Vt + kTailKeys * kTailLd;
    float* Sx = reinterpret_cast<float*>(Kt + 3 * kTailKeys * kTailLd);

    const int r = (int) blockIdx.y / sh.n_kv;
    const int h = (int) blockIdx.y % sh.n_kv;
    if (r >= rows) return;

    const bk::WindowSegs& at = a.kv.at_d ? *a.kv.at_d : a.kv.at;
    const SegKv* ctab = a.kv.c_d ? a.kv.c_d : a.kv.c;
    const int seg = at.n > 0 ? bk::seg_of(at, r) : 0;
    const int spk = a.plan_d->seg_prefix_keys[seg];
    if (skip_grouped && spk > 0) return;
    const int pos = a.pos[r];
    const int ch = (int) blockIdx.x;
    Split sp;
    int slot_off = 0;
    if (spk > 0) {
        sp = tail_split_of(pos, spk, a.tail_splits);
        slot_off = a.prefix_splits;
    } else {
        sp = split_of(pos, 0);
        slot_off = 0;
    }
    if (ch >= sp.chunks) return;

    const int kmin = (int) (sp.lo + ch * sp.len);
    const int kmax = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
    const SegKv cache = ctab[seg];

    const int tid = (int) threadIdx.x, lane = tid & 31, ds = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    int rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = g + 8 * e;
        rok[e] = rr < G;
        rhead[e] = h * G + (rok[e] ? rr : 0);
    }

    unsigned qf[KS][4], ql[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int e = ri & 1, d = ds * kTailSW + ks * 16 + 2 * t + (ri >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) r * sh.n_head + rhead[e]) * kHD + d);
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qf[ks][ri] = rok[e] ? *reinterpret_cast<const unsigned*>(&hi) : 0u;
            const float2 hf = __half22float2(hi);
            ql[ks][ri] = rok[e] ? pack_h2(v.x - hf.x, v.y - hf.y) : 0u;
        }

    const int t0 = kmin / kTailKeys, t1 = kmax / kTailKeys;
    const auto stage_raw = [&](int tile, int buf) {
        const int per_row = raw_row / 16, n = kTailKeys * per_row;
        for (int i = tid; i < n; i += kTailThreads) {
            const int j = i / per_row, c0 = i - j * per_row;
            const int key = tile * kTailKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const uint8_t* src = static_cast<const uint8_t*>(cache.k) +
                                 kv_elem(cache.cs, ok ? (int64_t) (key % (int) cache.cap) : 0, sh.n_kv, h, kHD, eb) * eb + 16 * c0;
            cp16(raw + buf * raw_stage + j * raw_row + 16 * c0, src, ok);
        }
    };
    const auto convert = [&](int tile, int buf) {
        const uint8_t* rv = raw + buf * raw_stage;
        constexpr int H = kHD / 2;
        for (int it = tid; it < kTailKeys * kHD / 4; it += kTailThreads) {
            const int j = it / (kHD / 4), i = (it - j * (kHD / 4)) * 2;
            const uint8_t* row = rv + j * raw_row;
            float x[2], y[2];
#pragma unroll
            for (int c0 = 0; c0 < 2; ++c0) {
                x[c0] = f8 ? float(reinterpret_cast<const __nv_fp8_e4m3*>(row)[i + c0])
                           : __half2float(reinterpret_cast<const __half*>(row)[i + c0]);
                y[c0] = f8 ? float(reinterpret_cast<const __nv_fp8_e4m3*>(row)[i + H + c0])
                           : __half2float(reinterpret_cast<const __half*>(row)[i + H + c0]);
            }
            *reinterpret_cast<__half2*>(Vt + j * kTailLd + i) = __floats2half2_rn(x[0], x[1]);
            *reinterpret_cast<__half2*>(Vt + j * kTailLd + i + H) = __floats2half2_rn(y[0], y[1]);
            const int kp = tile * kTailKeys + j;
            const float2* lo = reinterpret_cast<const float2*>(a.rope.lo) + (size_t) (kp & 255) * H;
            const float2* hi = reinterpret_cast<const float2*>(a.rope.hi) + (size_t) (kp >> 8) * H;
#pragma unroll
            for (int c0 = 0; c0 < 2; ++c0) {
                const float kx = x[c0] * a.k_norm[i + c0], ky = y[c0] * a.k_norm[i + H + c0];
                if (i + c0 < sh.rot) {
                    const float2 p = hi[i + c0], q = lo[i + c0];
                    const float co = p.x * q.x - p.y * q.y, si = p.y * q.x + p.x * q.y;
                    x[c0] = kx * co - ky * si;
                    y[c0] = ky * co + kx * si;
                } else {
                    x[c0] = kx;
                    y[c0] = ky;
                }
            }
            const __half2 kx2 = __floats2half2_rn(x[0], x[1]), ky2 = __floats2half2_rn(y[0], y[1]);
            *reinterpret_cast<__half2*>(Kt + j * kTailLd + i) = kx2;
            *reinterpret_cast<__half2*>(Kt + j * kTailLd + i + H) = ky2;
            const float2 hx = __half22float2(kx2), hy = __half22float2(ky2);
            *reinterpret_cast<__half2*>(Kl + j * kTailLd + i) = __floats2half2_rn(x[0] - hx.x, x[1] - hx.y);
            *reinterpret_cast<__half2*>(Kl + j * kTailLd + i + H) = __floats2half2_rn(y[0] - hy.x, y[1] - hy.y);
        }
    };

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float* sx_own = Sx + (size_t) ds * 16 * kTailSLd;

    stage_raw(t0, 0);
    cp_commit();
    for (int tile = t0; tile <= t1; ++tile) {
        const int buf = (tile - t0) & 1;
        cp_wait_all();
        __syncthreads();
        convert(tile, buf);
        if (tile < t1) stage_raw(tile + 1, buf ^ 1);
        cp_commit();
        __syncthreads();

        float s[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, Kt + ((lane & 7) + ((lane >> 4) << 3)) * kTailLd + ds * kTailSW + ks * 16 + ((lane >> 3) & 1) * 8);
            mma16816(s[0], qf[ks], b0, b1);
            mma16816(s[1], qf[ks], b2, b3);
            mma16816(s[0], ql[ks], b0, b1);
            mma16816(s[1], ql[ks], b2, b3);
            ldsm_x4(b0, b1, b2, b3, Kl + ((lane & 7) + ((lane >> 4) << 3)) * kTailLd + ds * kTailSW + ks * 16 + ((lane >> 3) & 1) * 8);
            mma16816(s[0], qf[ks], b0, b1);
            mma16816(s[1], qf[ks], b2, b3);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            *reinterpret_cast<float2*>(sx_own + g * kTailSLd + nt * 8 + 2 * t) = make_float2(s[nt][0], s[nt][1]);
            *reinterpret_cast<float2*>(sx_own + (g + 8) * kTailSLd + nt * 8 + 2 * t) = make_float2(s[nt][2], s[nt][3]);
        }
        __syncthreads();

        float p[2][2][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[2][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c0 = 0; c0 < 2; ++c0) {
                    const int off = (g + 8 * e) * kTailSLd + nt * 8 + 2 * t + c0;
                    float x = Sx[off] + Sx[16 * kTailSLd + off] + Sx[32 * kTailSLd + off] + Sx[48 * kTailSLd + off];
                    const int key = tile * kTailKeys + nt * 8 + 2 * t + c0;
                    const bool ok = key >= kmin && key <= kmax;
                    v[nt][c0] = ok ? x * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c0]);
                }
            mx = quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : exp2f(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c0 = 0; c0 < 2; ++c0) {
                    p[e][nt][c0] = v[nt][c0] == -INFINITY ? 0.f : exp2f(v[nt][c0] - mn);
                    sum += p[e][nt][c0];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
        const unsigned pa[4] = {pack_h2(p[0][0][0], p[0][0][1]), pack_h2(p[1][0][0], p[1][0][1]),
                                pack_h2(p[0][1][0], p[0][1][1]), pack_h2(p[1][1][0], p[1][1][1])};
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, Vt + ((lane & 7) + ((lane >> 3) & 1) * 8) * kTailLd + ds * kTailSW + dt * 8 + (lane >> 4) * 8);
            mma16816(o[dt], pa, b0, b1);
            mma16816(o[dt + 1], pa, b2, b3);
        }
    }

#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        if (!rok[e]) continue;
        if (spk > 0) {
            const bool valid = (m[e] != -INFINITY) && (L > 0.f);
            const float inv_l = valid ? (1.0f / L) : 0.f;
            uint32_t* out_u = reinterpret_cast<uint32_t*>(a.out) +
                              ((size_t) r * sh.n_head + rhead[e]) * kMaxChunks * kPartStride +
                              (size_t) (slot_off + ch) * kHalfPartStride;
            if (ds == 0 && t == 0) {
                reinterpret_cast<float*>(out_u)[0] = valid ? m[e] * kLn2 : -INFINITY;
                reinterpret_cast<float*>(out_u)[1] = valid ? L : 0.f;
            }
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                out_u[4 + (ds * kTailSW) / 2 + dt * 4 + t] =
                    valid ? pack_h2(o[dt][2 * e] * inv_l, o[dt][2 * e + 1] * inv_l) : 0u;
            }
        } else {
            float* out = a.out + (((size_t) r * sh.n_head + rhead[e]) * kMaxChunks + slot_off + ch) * kPartStride;
            if (ds == 0 && t == 0) {
                out[0] = m[e] * kLn2;
                out[1] = L;
            }
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                out[4 + ds * kTailSW + dt * 8 + 2 * t] = o[dt][2 * e];
                out[5 + ds * kTailSW + dt * 8 + 2 * t] = o[dt][2 * e + 1];
            }
        }
    }
}

// ---- Phase 3: Half-Bandwidth FP16 (grouped) / Exact FP32 (independent) Vectorized Merge ------------------------------
__global__ void __launch_bounds__(128)
attn_cascade_merge_kernel(Attn a, const CascadePlan* plan_d, int prefix_splits, int tail_splits, int rows, bool seg_batched) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ float wt[kMaxChunks];
    __shared__ float lc_sm[kMaxChunks];
    __shared__ float inv_l;
    const LayerShape& sh = a.sh;
    const int r = (int) blockIdx.x / sh.n_head, head = (int) blockIdx.x % sh.n_head;
    if (r >= rows) return;

    const bk::WindowSegs& at = a.kv.at_d ? *a.kv.at_d : a.kv.at;
    const int seg = at.n > 0 ? bk::seg_of(at, r) : 0;
    const int spk = plan_d->seg_prefix_keys[seg];
    int total_slots = 0;
    if (spk > 0) {
        const int pos_ref = seg_batched ? a.pos[(at.n > 0 ? at.row0[seg + 1] : rows) - 1] : a.pos[r];
        const Split sp = tail_split_of(pos_ref, spk, tail_splits);
        total_slots = prefix_splits + sp.chunks;
    } else {
        const Split sp = split_of(a.pos[r], 0);
        total_slots = sp.chunks;
    }

    const int d4 = (int) threadIdx.x;
    float4 A = make_float4(0.f, 0.f, 0.f, 0.f);
    if (spk > 0) {
        // Grouped Cascade path: FP16 half-bandwidth chunks inside each (r, head)'s disjoint kPartStride slice!
        const uint32_t* part_u = reinterpret_cast<const uint32_t*>(a.scratch) +
                                 ((size_t) r * sh.n_head + head) * kMaxChunks * kPartStride;
        if (threadIdx.x < 32) {
            const int lane = (int) threadIdx.x;
            const bool ok0 = lane < total_slots;
            const bool ok1 = (lane + 32) < total_slots;
            const float2 ml0 = ok0 ? *reinterpret_cast<const float2*>(part_u + (size_t) lane * kHalfPartStride)
                                   : make_float2(-INFINITY, 0.f);
            const float2 ml1 = ok1 ? *reinterpret_cast<const float2*>(part_u + (size_t) (lane + 32) * kHalfPartStride)
                                   : make_float2(-INFINITY, 0.f);
            const float M = warp_max(fmaxf(ml0.x, ml1.x));
            const float w0 = (ok0 && ml0.x > -INFINITY) ? expf(ml0.x - M) : 0.f;
            const float w1 = (ok1 && ml1.x > -INFINITY) ? expf(ml1.x - M) : 0.f;
            if (ok0) { const float lw0 = ml0.y * w0; wt[lane] = lw0; lc_sm[lane] = lw0; }
            if (ok1) { const float lw1 = ml1.y * w1; wt[lane + 32] = lw1; lc_sm[lane + 32] = lw1; }
            __syncwarp();
            if (lane == 0) {
                float L = 0.f;
                for (int c = 0; c < total_slots; ++c) L += lc_sm[c];
                inv_l = L > 0.f ? 1.0f / L : 0.0f;
            }
        }
        __syncthreads();
        for (int c = 0; c < total_slots; ++c) {
            const float w = wt[c];
            if (w == 0.f) continue;
            const uint2 u = reinterpret_cast<const uint2*>(part_u + (size_t) c * kHalfPartStride + 4)[d4];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            A.x = fmaf(f0.x, w, A.x);
            A.y = fmaf(f0.y, w, A.y);
            A.z = fmaf(f1.x, w, A.z);
            A.w = fmaf(f1.y, w, A.w);
        }
    } else {
        // Independent path: bit-exact FP32 merge matching attn_merge_kernel.
        const float* part = a.scratch + ((size_t) r * sh.n_head + head) * kMaxChunks * kPartStride;
        if (threadIdx.x < 32) {
            const int lane = (int) threadIdx.x;
            const bool ok0 = lane < total_slots;
            const bool ok1 = (lane + 32) < total_slots;
            const float2 ml0 = ok0 ? *reinterpret_cast<const float2*>(part + (size_t) lane * kPartStride)
                                   : make_float2(-INFINITY, 0.f);
            const float2 ml1 = ok1 ? *reinterpret_cast<const float2*>(part + (size_t) (lane + 32) * kPartStride)
                                   : make_float2(-INFINITY, 0.f);
            const float M = warp_max(fmaxf(ml0.x, ml1.x));
            const float w0 = (ok0 && ml0.x > -INFINITY) ? expf(ml0.x - M) : 0.f;
            const float w1 = (ok1 && ml1.x > -INFINITY) ? expf(ml1.x - M) : 0.f;
            if (ok0) { wt[lane] = w0; lc_sm[lane] = ml0.y; }
            if (ok1) { wt[lane + 32] = w1; lc_sm[lane + 32] = ml1.y; }
            __syncwarp();
            if (lane == 0) {
                float L = 0.f;
                for (int c = 0; c < total_slots; ++c) L += lc_sm[c] * wt[c];
                inv_l = L > 0.f ? 1.0f / L : 0.0f;
            }
        }
        __syncthreads();
        for (int c = 0; c < total_slots; ++c) {
            const float w = wt[c];
            const float4 v = reinterpret_cast<const float4*>(part + (size_t) c * kPartStride + 4)[d4];
            A.x += v.x * w;
            A.y += v.y * w;
            A.z += v.z * w;
            A.w += v.w * w;
        }
    }
    const float sc = inv_l;
    A.x *= sc;
    A.y *= sc;
    A.z *= sc;
    A.w *= sc;
    const size_t base_out = ((size_t) r * sh.n_head + head) * kHD + (size_t) d4 * 4;
    if (a.act) {
        uint16_t* dst = static_cast<uint16_t*>(a.act) + base_out;
        dst[0] = bk::bf16_from_f32(A.x);
        dst[1] = bk::bf16_from_f32(A.y);
        dst[2] = bk::bf16_from_f32(A.z);
        dst[3] = bk::bf16_from_f32(A.w);
    } else {
        *reinterpret_cast<float4*>(a.out + base_out) = A;
    }
}

}  // namespace

void derive_prefix_kv_cascade(const SegKv& kv, const float* k_norm, RopeTab rope, const LayerShape& sh, KvType kv_type,
                              int64_t n_keys, uint8_t* k_i8, uint8_t* v_t_fp8, void* stream) {
    if (n_keys <= 0) return;
    if (sh.hd != kHD || !sh.one || (n_keys & 31) != 0)
        throw std::invalid_argument("gemma4 derive_prefix_kv_cascade: requires hd=512, k_eq_v=true, n_keys % 32 == 0");
    const dim3 grid((unsigned) n_keys, (unsigned) sh.n_kv);
    derive_prefix_kv_cascade_kernel<<<grid, kHD / 2, 0, (cudaStream_t) stream>>>(
        kv, k_norm, rope, sh.n_kv, sh.rot, kv_type == KvType::F8, k_i8, v_t_fp8);
    check("derive_prefix_kv_cascade");
}

void attn_decode_cascade(const CascadeAttn& ca, int rows, void* stream) {
    if (rows <= 0) return;
    const Attn& a = ca.base;
    if (a.sh.hd != kHD || !a.sh.one || a.kv_type != KvType::F8 || !ca.plan_d || ca.total_tiles <= 0) {
        attn_decode(a, rows, stream);
        return;
    }
    cudaStream_t st = (cudaStream_t) stream;
    const int prefix_splits = std::clamp(ca.prefix_splits, 1, kCascadePrefixSplitsMax);
    const int tail_splits = std::clamp(ca.tail_splits > 0 ? ca.tail_splits : 16, 1, kCascadeTailSplitsMax);

    // 1. Phase 1: BM=80 INT8-QK + FP8-PV Fully Double-Buffered Cascade Prefix Kernel
    {
        static bool smem_raised = false;
        if (!smem_raised) {
            cudaFuncSetAttribute(attn_cascade_prefix_i8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kCascadePrefixSmem);
            smem_raised = true;
        }
        PrefixArgs pa;
        pa.q = a.q;
        pa.plan_d = ca.plan_d;
        pa.sh = a.sh;
        for (int i = 0; i < kMaxCascadeGroups; ++i) {
            pa.k_i8[i] = ca.k_i8[i];
            pa.v_t_fp8[i] = ca.v_t_fp8[i];
        }
        pa.prefix_splits = prefix_splits;
        pa.scratch = a.scratch;
        const dim3 grid((unsigned) ca.total_tiles, (unsigned) a.sh.n_kv, (unsigned) prefix_splits);
        bk::launch_pdl(attn_cascade_prefix_i8_kernel, grid, dim3(kThreads), kCascadePrefixSmem, st, pa);
        check("prefix_i8");
    }

    // 2. Phase 2: Segment-Batched Tail (for grouped segments, both G<=8 and G==16) + Exact Independent Tail
    const int G = a.sh.n_head / a.sh.n_kv;
    const bool use_seg_tail = (ca.n_segs > 0) && (G <= 8 || G == 16);
    {
        TailArgs ta;
        ta.q = a.q;
        ta.pos = a.pos;
        ta.k_norm = a.k_norm;
        ta.rope = a.rope;
        ta.sh = a.sh;
        ta.kv_type = a.kv_type;
        ta.kv = a.kv;
        ta.plan_d = ca.plan_d;
        ta.prefix_splits = prefix_splits;
        ta.tail_splits = tail_splits;
        ta.out = a.scratch;
        if (use_seg_tail) {
            const int msr = ca.max_seg_rows > 0 ? ca.max_seg_rows : rows;
            auto launch_seg_tail = [&](auto tag_p, auto tag_g16) {
                constexpr int kP = decltype(tag_p)::value;
                constexpr bool kG16 = decltype(tag_g16)::value;
                constexpr int kSR = kG16 ? kP : kP * 2;
                constexpr size_t kSm = seg_tail_smem_bytes<kP>();
                static bool raised = false;
                if (!raised) {
                    cudaFuncSetAttribute(attn_cascade_seg_tail_kernel<kP, kG16>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSm);
                    raised = true;
                }
                const int max_seg_chunks = (msr + kSR - 1) / kSR;
                const dim3 grid((unsigned) tail_splits, (unsigned) (ca.n_segs * max_seg_chunks), (unsigned) a.sh.n_kv);
                bk::launch_pdl(attn_cascade_seg_tail_kernel<kP, kG16>, grid, dim3(kTailThreads), kSm, st,
                               ta, rows, ca.n_segs, max_seg_chunks);
            };
            if (G == 16) {
                if (msr <= 1) launch_seg_tail(std::integral_constant<int, 1>{}, std::true_type{});
                else if (msr <= 2) launch_seg_tail(std::integral_constant<int, 2>{}, std::true_type{});
                else launch_seg_tail(std::integral_constant<int, 3>{}, std::true_type{});
            } else {
                if (msr <= 2) launch_seg_tail(std::integral_constant<int, 1>{}, std::false_type{});
                else if (msr <= 4) launch_seg_tail(std::integral_constant<int, 2>{}, std::false_type{});
                else launch_seg_tail(std::integral_constant<int, 3>{}, std::false_type{});
            }
            check("seg_tail");
        }
        if (!use_seg_tail || ca.has_independent) {
            const size_t tail_smem = 2 * (size_t) kTailKeys * kHD + 3 * (size_t) kTailKeys * kTailLd * 2 +
                                     (size_t) kTailDS * 16 * kTailSLd * 4;
            static bool tail_smem_raised = false;
            if (!tail_smem_raised) {
                cudaFuncSetAttribute(attn_cascade_tail_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) tail_smem);
                tail_smem_raised = true;
            }
            const int tail_grid_x = ca.has_independent ? (int) chunk_bound(a.max_keys) : tail_splits;
            const dim3 grid((unsigned) tail_grid_x, (unsigned) (rows * a.sh.n_kv));
            bk::launch_pdl(attn_cascade_tail_kernel, grid, dim3(kTailThreads), tail_smem, st, ta, rows, use_seg_tail);
            check("tail");
        }
    }

    // 3. Phase 3: Vectorized Float4 Merge prefix + tail
    bk::launch_pdl(attn_cascade_merge_kernel, dim3((unsigned) (rows * a.sh.n_head)), dim3(128), 0, st,
                   a, ca.plan_d, prefix_splits, tail_splits, rows, use_seg_tail);
    check("merge");
}

}  // namespace basalt::models::gemma4
