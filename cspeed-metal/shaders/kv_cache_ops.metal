// shaders/kv_cache_ops.metal
// Fused Paged KV Quantize+Scatter (FP16 / INT8 / NVFP4-E2M1) and Copy-on-Write Block Fork kernels.
#include "cspeed_common.metal"

// Grid: (n_tokens, n_kv_heads, 1), Threadgroup: (32, 1, 1) (1 SIMD-group per (token, kv_head) row).
// Each SIMD-group cooperatively computes exact group scales via simd_max and writes quantized K & V
// directly into the physical paged block pool with zero intermediate memory traffic.
kernel void kv_quant_scatter_kernel(
    device const half*          k_in          [[buffer(0)]],
    device const half*          v_in          [[buffer(1)]],
    device const int*           slot_mapping  [[buffer(2)]],
    device uchar*               k_pool        [[buffer(3)]],
    device uchar*               v_pool        [[buffer(4)]],
    constant KvScatterParams&   p             [[buffer(5)]],
    uint3                       tgid          [[threadgroup_position_in_grid]],
    uint                        lane          [[thread_index_in_simdgroup]]
) {
    const uint tok = tgid.x;
    const uint kvh = tgid.y;
    if (tok >= p.n_tokens || kvh >= p.n_kv_heads) return;

    const int slot = slot_mapping[tok];
    if (slot < 0) return;

    const uint phys_blk = uint(slot) >> kPagedKvBlockShift;
    const uint blk_off  = uint(slot) & kPagedKvBlockMask;

    // Pool layout: [num_blocks][block_size][n_kv_heads][row_bytes]
    const ulong pool_row_off = (ulong(phys_blk) * p.block_size + blk_off) * p.n_kv_heads * p.row_bytes
                             + ulong(kvh) * p.row_bytes;
    const ulong in_off = (ulong(tok) * p.n_kv_heads + kvh) * p.head_dim;

    device const half* k_src = k_in + in_off;
    device const half* v_src = v_in + in_off;
    device uchar* k_dst = k_pool + pool_row_off;
    device uchar* v_dst = v_pool + pool_row_off;

    if (p.kv_format == KV_FMT_FP16) {
        device half* kd = reinterpret_cast<device half*>(k_dst);
        device half* vd = reinterpret_cast<device half*>(v_dst);
        for (uint d = lane; d < p.head_dim; d += 32) {
            kd[d] = k_src[d];
            vd[d] = v_src[d];
        }
    } else if (p.kv_format == KV_FMT_INT8) {
        // Group size = 32 -> 1 SIMD-group maps 1:1 to each 32-element quantization group!
        device char* kd = reinterpret_cast<device char*>(k_dst);
        device char* vd = reinterpret_cast<device char*>(v_dst);
        device half* ks = reinterpret_cast<device half*>(k_dst + p.head_dim);
        device half* vs = reinterpret_cast<device half*>(v_dst + p.head_dim);
        const uint n_groups = p.head_dim >> 5;
        for (uint g = 0; g < n_groups; ++g) {
            const uint d = (g << 5) + lane;
            const float kv = float(k_src[d]);
            const float vv = float(v_src[d]);
            const float k_amax = simd_max(fabs(kv));
            const float v_amax = simd_max(fabs(vv));
            const float k_sc = (k_amax > 1e-7f) ? (k_amax / 127.0f) : 1.0f;
            const float v_sc = (v_amax > 1e-7f) ? (v_amax / 127.0f) : 1.0f;
            const float k_inv = (k_amax > 1e-7f) ? (127.0f / k_amax) : 0.0f;
            const float v_inv = (v_amax > 1e-7f) ? (127.0f / v_amax) : 0.0f;
            kd[d] = char(clamp(int(rint(kv * k_inv)), -127, 127));
            vd[d] = char(clamp(int(rint(vv * v_inv)), -127, 127));
            if (lane == 0) {
                ks[g] = half(k_sc);
                vs[g] = half(v_sc);
            }
        }
    } else {
        // NVFP4-E2M1: Group size = 16 -> 2 sub-groups per 32-lane SIMD-group!
        // Lanes 0..15 handle group 2*g, lanes 16..31 handle group 2*g + 1.
        device half* ks = reinterpret_cast<device half*>(k_dst + (p.head_dim >> 1));
        device half* vs = reinterpret_cast<device half*>(v_dst + (p.head_dim >> 1));
        const uint half_lane = lane & 15u;
        const uint sub_grp   = lane >> 4;  // 0 or 1
        const uint n_chunks32 = p.head_dim >> 5;

        for (uint c = 0; c < n_chunks32; ++c) {
            const uint g = (c << 1) + sub_grp;
            const uint d = (g << 4) + half_lane;
            const float kv = float(k_src[d]);
            const float vv = float(v_src[d]);

            // Butterfly 16-lane sub-group max reduction via simd_shuffle_xor
            float k_amax = fabs(kv);
            float v_amax = fabs(vv);
            k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 8));
            k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 4));
            k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 2));
            k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 1));

            v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 8));
            v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 4));
            v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 2));
            v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 1));

            const float k_sc  = (k_amax > 1e-7f) ? (k_amax / 6.0f) : 1.0f;
            const float v_sc  = (v_amax > 1e-7f) ? (v_amax / 6.0f) : 1.0f;
            const float k_inv = (k_amax > 1e-7f) ? (6.0f / k_amax) : 0.0f;
            const float v_inv = (v_amax > 1e-7f) ? (6.0f / v_amax) : 0.0f;

            uchar kq = quantize_e2m1_scalar(kv * k_inv);
            uchar vq = quantize_e2m1_scalar(vv * v_inv);

            // Pack pairs (even lane = low nibble, odd lane = high nibble)
            uchar kq_hi = simd_shuffle_xor(kq, 1);
            uchar vq_hi = simd_shuffle_xor(vq, 1);
            if ((half_lane & 1u) == 0u) {
                k_dst[d >> 1] = (kq & 0x0Fu) | (kq_hi << 4);
                v_dst[d >> 1] = (vq & 0x0Fu) | (vq_hi << 4);
            }
            if (half_lane == 0u) {
                ks[g] = half(k_sc);
                vs[g] = half(v_sc);
            }
        }
    }
}

// GPU Copy-on-Write Block Fork Kernel: copies `n_ops` physical KV blocks in 128-bit coalesced transactions.
// Grid: (n_ops, 1, 1), Threadgroup: (256, 1, 1).
kernel void kv_cow_copy_blocks_kernel(
    device uchar*       k_pool       [[buffer(0)]],
    device uchar*       v_pool       [[buffer(1)]],
    device const int*   src_blocks   [[buffer(2)]],
    device const int*   dst_blocks   [[buffer(3)]],
    constant uint&      block_bytes  [[buffer(4)]],
    uint                op_idx       [[threadgroup_position_in_grid]],
    uint                tid          [[thread_index_in_threadgroup]],
    uint                nt           [[threads_per_threadgroup]]
) {
    const int src_b = src_blocks[op_idx];
    const int dst_b = dst_blocks[op_idx];
    if (src_b < 0 || dst_b < 0 || src_b == dst_b) return;

    const ulong src_off = ulong(src_b) * block_bytes;
    const ulong dst_off = ulong(dst_b) * block_bytes;

    // 16-byte vectorized path when block_bytes is 16-byte aligned (always true for block_size=32)
    const uint n_vec = block_bytes >> 4;
    device const uint4* ks = reinterpret_cast<device const uint4*>(k_pool + src_off);
    device uint4*       kd = reinterpret_cast<device uint4*>(k_pool + dst_off);
    device const uint4* vs = reinterpret_cast<device const uint4*>(v_pool + src_off);
    device uint4*       vd = reinterpret_cast<device uint4*>(v_pool + dst_off);

    for (uint i = tid; i < n_vec; i += nt) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
    const uint rem_base = n_vec << 4;
    for (uint i = rem_base + tid; i < block_bytes; i += nt) {
        k_pool[dst_off + i] = k_pool[src_off + i];
        v_pool[dst_off + i] = v_pool[src_off + i];
    }
}
