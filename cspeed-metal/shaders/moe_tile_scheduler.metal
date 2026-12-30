// shaders/moe_tile_scheduler.metal
// DeepGEMM / DeepEP / cspeed Wide-Batch Compact GPU Expert Tile Descriptor Builder
// + Fused Inkling-2-Mini MoE Weighted Sum + Short-Conv Ring Update + Residual Finish.
#include "cspeed_common.metal"

// Single-SIMD-Group O(1) Expert Tile Descriptor Builder (ported from cspeed expert_tile.cuh).
// Grid: (1, 1, 1), Threadgroup: (32, 1, 1).
// Supports up to 256 experts (8 experts per SIMD lane) with zero host synchronization!
kernel void build_expert_tiles_kernel(
    device const uint*     expert_counts   [[buffer(0)]],  // [n_experts]
    device const uint*     expert_offsets  [[buffer(1)]],  // [n_experts] (exclusive prefix sum of counts)
    device ExpertTileDesc* tile_descs      [[buffer(2)]],  // [max_tiles]
    device uint*           total_tiles_out [[buffer(3)]],  // [1]
    constant uint&         n_experts       [[buffer(4)]],
    constant uint&         tile_tokens     [[buffer(5)]],  // e.g. 8, 16, or 32
    uint                   lane            [[thread_index_in_simdgroup]]
) {
    uint running_tiles = 0;
    const uint n_chunks = (n_experts + 31u) >> 5;

    for (uint ch = 0; ch < n_chunks; ++ch) {
        const uint e = (ch << 5) + lane;
        const uint cnt = (e < n_experts) ? expert_counts[e] : 0u;
        const uint nt  = (cnt > 0u) ? ((cnt + tile_tokens - 1u) / tile_tokens) : 0u;

        // Hardware 1-cycle SIMD exclusive prefix sum across 32 experts!
        const uint local_off = simd_prefix_exclusive_sum(nt);
        const uint chunk_sum = simd_sum(nt);

        if (e < n_experts && nt > 0u) {
            const uint base_tile = running_tiles + local_off;
            const uint base_pair = expert_offsets[e];
            for (uint t = 0; t < nt; ++t) {
                const uint rem = cnt - t * tile_tokens;
                tile_descs[base_tile + t] = ExpertTileDesc{
                    e,
                    base_pair + t * tile_tokens,
                    min(tile_tokens, rem),
                    t
                };
            }
        }
        running_tiles += chunk_sum;
    }
    if (lane == 0u) {
        total_tiles_out[0] = running_tiles;
    }
}

// Fused Inkling-2-Mini MoE Weighted Expert Sum + Causal Short-Conv Ring + Scaled Residual Finish.
// Direct Apple M5 Metal port of cspeed/src/models/inkling2/kernels/experts.cu (`finish_rows_kernel`).
// Eliminates 3 separate memory passes (expert reduction -> short-conv -> ring write + residual add).
// Grid: ((width + 255) / 256, 1, 1), Threadgroup: (256, 1, 1).
kernel void fused_moe_conv_finish_kernel(
    device const float*           expert_rows [[buffer(0)]],  // [n_rows, top_k, width]
    device const float*           weights     [[buffer(1)]],  // [n_rows, top_k]
    device const float*           conv_taps   [[buffer(2)]],  // [width, conv_len]
    device float*                 conv_ring   [[buffer(3)]],  // [conv_ring, width] (updated in-place!)
    device const float*           resid       [[buffer(4)]],  // [n_rows, width]
    device const int*             positions   [[buffer(5)]],  // [n_rows]
    device float*                 out         [[buffer(6)]],  // [n_rows, width]
    constant MoeConvFinishParams& p           [[buffer(7)]],
    uint                          gid         [[thread_position_in_grid]]
) {
    const uint c = gid;
    if (c >= p.width) return;

    const uint K = p.conv_len;   // typically 4
    const uint ring_mask = p.conv_ring - 1u;

    // Load short-conv taps into registers once (channel-stationary!).
    float tap[8];
    for (uint j = 0; j < K && j < 8u; ++j) {
        tap[j] = conv_taps[ulong(c) * K + (K - 1u - j)];
    }

    float xs[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint r = 0; r < p.n_rows; ++r) {
        // Shift causal history window in registers (zero memory traffic for intra-window taps!)
        for (int j = int(K) - 1; j > 0; --j) {
            xs[j] = xs[j - 1];
        }

        // Exact slot-order FMA reduction over active experts for token r
        float x = 0.0f;
        const ulong row_base = ulong(r) * p.top_k;
        for (uint q = 0; q < p.top_k; ++q) {
            x = fma(weights[row_base + q], expert_rows[(row_base + q) * p.width + c], x);
        }
        xs[0] = x;

        // Causal short convolution combining register window + persistent ring buffer
        float acc = 0.0f;
        const int pos = positions[r];
        for (uint j = 0; j < K; ++j) {
            float xj;
            if (r >= j) {
                xj = xs[j];
            } else {
                const int prev_p = pos - int(j);
                xj = (prev_p < 0) ? 0.0f : conv_ring[ulong(uint(prev_p) & ring_mask) * p.width + c];
            }
            acc = fma(tap[j], xj, acc);
        }

        // Fused Inkling-2-Mini normalized residual output + ring update
        const ulong idx = ulong(r) * p.width + c;
        out[idx] = (acc + x) * p.inv_sqrt_conv_p1 + resid[idx];
        conv_ring[ulong(uint(pos) & ring_mask) * p.width + c] = x;
    }
}
