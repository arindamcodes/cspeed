// shaders/m5_mpp_gemm.metal
// Apple M5 (applegpu_g17g) Metal 4 Neural Accelerator GEMM Kernels using
// MetalPerformancePrimitives (`mpp::tensor_ops::matmul2d`) + Block-Scaled Quantized GEMM.
//
// Exploits Apple M5's per-core GPU Neural Accelerators directly from custom MSL shaders:
//   1. `m5_mpp_gemm_fp16_kernel`:  half x half -> float (64x32 tiles, 4 SIMD-groups via MPP)
//   2. `m5_mpp_gemm_w8a16_kernel`: half x int8_t -> float (hardware M5 INT8 tensor op + block scales!)
//   3. `m5_simd_gemm_w4a16_kernel`: DeepGEMM-style group-scaled NVFP4-E2M1 x FP16 -> FP32 simdgroup_matrix
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

#include "cspeed_common.metal"

#if __METAL_VERSION__ >= 400
// =================================================================================================
// Apple M5 Hardware Neural Accelerator FP16 GEMM (v2: 64x64 tiles + static_slice + L2 Tile Swizzle!)
// Grid: ((N + 63)/64, (M + 63)/64, 1), Threadgroup: 128 threads (4 SIMD-groups)
// =================================================================================================
kernel void m5_mpp_gemm_fp16_kernel(
    device half*            A_ptr [[buffer(0)]],
    device half*            B_ptr [[buffer(1)]],
    device float*           C_ptr [[buffer(2)]],
    constant MppGemmParams& p     [[buffer(3)]],
    uint2                   tgid  [[threadgroup_position_in_grid]],
    uint2                   ngrid [[threadgroups_per_grid]]
) {
    // DeepGEMM / Modular MAX 2D L2 cache swizzle (groups of 8 along M -> maximizes L2 hit rate on B!)
    constexpr uint kGroupM = 8u;
    const uint linear = tgid.y * ngrid.x + tgid.x;
    const uint tiles_per_grp = kGroupM * ngrid.x;
    const uint grp_id = linear / tiles_per_grp;
    const uint first_m = grp_id * kGroupM;
    const uint grp_size_m = min(ngrid.y - first_m, kGroupM);
    const uint rem = linear - grp_id * tiles_per_grp;
    const uint tile_m = first_m + (rem % grp_size_m);
    const uint tile_n = rem / grp_size_m;

    const int row0 = int(tile_m) * 64;
    const int col0 = int(tile_n) * 64;

    tensor<device half,  dextents<int32_t, 2>, tensor_inline> A(A_ptr, dextents<int32_t, 2>(int(p.K), int(p.M)));
    tensor<device half,  dextents<int32_t, 2>, tensor_inline> B(B_ptr, dextents<int32_t, 2>(int(p.N), int(p.K)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(C_ptr, dextents<int32_t, 2>(int(p.N), int(p.M)));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, false, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, row0);
    auto mB = B.slice(col0, 0);
    auto mC = C.slice(col0, row0);
    op.run(mA, mB, mC);
}

// =================================================================================================
// Apple M5 Hardware Neural Accelerator W8A16 Block-Scaled GEMM (DeepGEMM-inspired!):
//   A: [M, K] half, B_q: [K, N] int8_t, scales_B: [K/group_size, N] half -> C: [M, N] float
// Loops over K in tiles of 32 (matching group_size=32) using M5 hardware half x int8_t Neural
// Accelerator ops and cooperative_tensor in-register scale fusion!
// =================================================================================================
kernel void m5_mpp_gemm_w8a16_kernel(
    device half*            A_ptr      [[buffer(0)]],
    device int8_t*          Bq_ptr     [[buffer(1)]],
    device half*            scales_ptr [[buffer(2)]],  // [K/32, N]
    device float*           C_ptr      [[buffer(3)]],
    constant MppGemmParams& p          [[buffer(4)]],
    uint2                   tgid       [[threadgroup_position_in_grid]]
) {
    tensor<device half,   dextents<int32_t, 2>, tensor_inline> A(A_ptr,  dextents<int32_t, 2>(int(p.K), int(p.M)));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> B(Bq_ptr, dextents<int32_t, 2>(int(p.N), int(p.K)));
    tensor<device float,  dextents<int32_t, 2>, tensor_inline> C(C_ptr,  dextents<int32_t, 2>(int(p.N), int(p.M)));

    constexpr int TILE_K = 32;
    constexpr auto desc = matmul2d_descriptor(
        64, 32, TILE_K,
        false, false, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int row0 = int(tgid.y) * 64;
    const int col0 = int(tgid.x) * 32;
    auto mC = C.slice(col0, row0);

    // Final FP32 cooperative accumulator kept 100% in registers!
    auto accT = op.get_destination_cooperative_tensor<
        decltype(A.slice(0, row0)), decltype(B.slice(col0, 0)), float>();
    #pragma unroll
    for (uint16_t i = 0; i < accT.get_capacity(); ++i) {
        if (accT.is_valid_element(i)) accT[i] = 0.0f;
    }

    for (int k = 0; k < int(p.K); k += TILE_K) {
        auto mA = A.slice(k, row0);
        auto mB = B.slice(col0, k);
        auto tileT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        op.run(mA, mB, tileT);

        const int g = k >> 5;
        #pragma unroll
        for (uint16_t i = 0; i < accT.get_capacity(); ++i) {
            if (accT.is_valid_element(i)) {
                auto coord = accT.get_multidimensional_index(i);
                const int n_idx = col0 + coord[0];
                const float sc = (n_idx < int(p.N)) ? float(scales_ptr[ulong(g) * p.N + n_idx]) : 0.0f;
                accT[i] += tileT[i] * sc;
            }
        }
    }
    accT.store(mC);
}
#endif

// =================================================================================================
// High-Throughput simdgroup_matrix W4A16 (NVFP4-E2M1) Block-Scaled GEMM (32x32 tiles, 4 SIMD-groups)
// Works on every Apple Silicon GPU + M5; fuses E2M1 dequant directly into threadgroup tile staging.
//   A: [M, K] half, B_q: [N, K/2] uchar (row-major packed E2M1), scales_B: [N, K/16] half -> C: [M, N] float
// Grid: ((N + 31)/32, (M + 31)/32, 1), Threadgroup: (128, 1, 1)
// =================================================================================================
kernel void m5_simd_gemm_w4a16_kernel(
    device const half*      A_ptr      [[buffer(0)]],
    device const uchar*     Bq_ptr     [[buffer(1)]],
    device const half*      scales_ptr [[buffer(2)]],
    device float*           C_ptr      [[buffer(3)]],
    constant MppGemmParams& p          [[buffer(4)]],
    uint2                   tgid       [[threadgroup_position_in_grid]],
    uint                    tid        [[thread_index_in_threadgroup]],
    uint                    sg_id      [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32, BN = 32, BK = 32;
    constexpr uint PAD = 8;
    threadgroup half As[BM][BK + PAD];
    threadgroup half Bs[BN][BK + PAD];  // Stored as [N_tile][BK] -> transposed load for MMA!

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;

    // 4 SIMD-groups cover 2x2 quadrants of 16x16 each (2x2 simdgroup_float8x8 per sg)
    const uint sg_r = (sg_id >> 1) * 16u;
    const uint sg_c = (sg_id & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_k_groups = p.K >> 4;
    const uint k_half = p.K >> 1;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // Cooperative load A[32x32]
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gr = row0 + r;
            uint gc = k0 + c;
            As[r][c] = (gr < p.M && gc < p.K) ? A_ptr[ulong(gr) * p.K + gc] : 0.0h;
        }
        // Cooperative load & branchless NVFP4-E2M1 dequantize B[32x32] (16 pairs per row)
        for (uint idx = tid; idx < BN * (BK >> 1); idx += 128u) {
            uint n = idx >> 4;
            uint k_pair = idx & 15u;
            uint gn = col0 + n;
            uint gk = k0 + (k_pair << 1);
            if (gn < p.N && gk < p.K) {
                uchar packed = Bq_ptr[ulong(gn) * k_half + (gk >> 1)];
                half sc = scales_ptr[ulong(gn) * n_k_groups + (gk >> 4)];
                Bs[n][(k_pair << 1)]     = kE2M1Lut[packed & 0x0Fu] * sc;
                Bs[n][(k_pair << 1) + 1] = kE2M1Lut[packed >> 4] * sc;
            } else {
                Bs[n][(k_pair << 1)]     = 0.0h;
                Bs[n][(k_pair << 1) + 1] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < BK; k += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_r][k],      BK + PAD);
            simdgroup_load(a1, &As[sg_r + 8u][k], BK + PAD);
            simdgroup_load(b0, &Bs[sg_c][k],      BK + PAD, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_c + 8u][k], BK + PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store C tile with bounds safety via threadgroup scratch
    threadgroup float Cs[BM][BN];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], &Cs[sg_r + i * 8u][sg_c + j * 8u], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < p.M && gc < p.N) {
            C_ptr[ulong(gr) * p.N + gc] = Cs[r][c];
        }
    }
}
