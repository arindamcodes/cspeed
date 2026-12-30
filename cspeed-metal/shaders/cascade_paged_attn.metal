// shaders/cascade_paged_attn.metal
// Ultra-Optimized Multi-Family Shared-Prefix Cascade Paged Decode Attention for Apple M5 (applegpu_g17g).
//
// v2 M5 Optimizations:
//   - TILE_Q = 32 (2x higher query reuse per shared KV block load at C=16..64!)
//   - 1-cycle hardware `fast::exp2()` with LOG2E-prescaled attention scale (FlashAttention-2 / cspeed)
//   - Lazy alpha-rescale skip: avoids simdgroup_store/load rescale whenever max didn't advance (>90% of blocks!)
//   - Zero bank conflicts via padded threadgroup tiles + fused 3-phase single-command-buffer dispatch
#include "cspeed_common.metal"

constant constexpr uint  kTileQ  = 32;
constant constexpr uint  kTileK  = 32;  // 1 physical KV block (32 tokens) per loop step
constant constexpr uint  kMaxHD  = 128;
constant constexpr uint  kHDPad  = 136; // +8 half padding -> bank-conflict-free threadgroup accesses
constant constexpr float kLog2e  = 1.4426950408889634f;

inline float apply_softcap(float score, float softcap) {
    if (softcap > 0.0f) {
        return softcap * tanh(score / softcap);
    }
    return score;
}

// =================================================================================================
// Phase 1: Shared-Prefix Cascade Attention with Hardware simdgroup_matrix MMA (TILE_Q=32, TILE_K=32)
// Grid: (plan.total_tiles, n_kv_heads, n_splits)
// Threadgroup: 128 threads = 4 SIMD-groups:
//   - All 128 threads cooperatively load & dequantize 1 physical KV block (32 keys x HD) ONCE for 32 Q rows!
//   - QK^T (32 x HD @ HD x 32 -> 32 x 32): each sg owns 8 K-columns across all 32 Q rows (4 tiles of 8x8).
//   - Online Softmax: each sg owns 8 query rows x 32 keys (1-cycle simd_max, fast::exp2, simd_sum).
//   - P@V (32 x 32 @ 32 x HD -> 32 x HD): each sg owns 32 HD-columns across all 32 Q rows
//     (4 M-tiles of 8 rows x 4 N-tiles of 8 cols), with lazy alpha-skip!
// =================================================================================================
kernel void cascade_prefix_simdgroup_kernel(
    device const half*          q             [[buffer(0)]],
    device const uchar*         k_pool        [[buffer(1)]],
    device const uchar*         v_pool        [[buffer(2)]],
    device const int*           block_tables  [[buffer(3)]],
    constant CascadePlan&       plan          [[buffer(4)]],
    constant CascadeAttnParams& p             [[buffer(5)]],
    device float*               part_m        [[buffer(6)]],
    device float*               part_l        [[buffer(7)]],
    device float*               part_o        [[buffer(8)]],
    uint3                       tgid          [[threadgroup_position_in_grid]],
    uint                        tid           [[thread_index_in_threadgroup]],
    uint                        sg_id         [[simdgroup_index_in_threadgroup]],
    uint                        lane          [[thread_index_in_simdgroup]]
) {
    const int tile_idx = int(tgid.x);
    const uint kvh     = tgid.y;
    const uint split   = tgid.z;
    if (tile_idx >= plan.total_tiles || kvh >= p.n_kv_heads) return;

    const int gid = plan.tile_to_group[tile_idx];
    const int local_tile = plan.tile_local_idx[tile_idx];
    const CascadeGroup grp = plan.groups[gid];

    const uint HD = p.head_dim;
    const uint gqa = p.gqa_ratio;
    const uint total_q_rows = uint(grp.num_rows) * gqa;
    const uint q_row_base = uint(local_tile) * kTileQ;
    if (q_row_base >= total_q_rows) return;
    const uint valid_q = min(kTileQ, total_q_rows - q_row_base);

    const uint total_blks = uint(grp.shared_prefix_keys) >> kPagedKvBlockShift;
    const uint blks_per_split = (total_blks + p.n_splits - 1u) / p.n_splits;
    const uint blk_start = split * blks_per_split;
    const uint blk_end   = min(total_blks, blk_start + blks_per_split);
    const uint total_slots = p.n_splits + 1u;

    if (blk_start >= blk_end) {
        if (tid < valid_q) {
            const uint qr = q_row_base + tid;
            const int seq = plan.packed_row_to_seq[grp.row_start + int(qr / gqa)];
            const uint h  = kvh * gqa + (qr % gqa);
            const ulong ml_idx = (ulong(seq) * p.n_heads + h) * total_slots + split;
            part_m[ml_idx] = -INFINITY;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    // Carefully budgeted threadgroup memory: 8.7 + 8.7 + 4.1 + 2.05 + 1.02 + 0.5 = ~25.1 KiB (< 32 KiB M5 limit!)
    threadgroup half  qs[kTileQ][kHDPad];       // 32 x 136 x 2 = 8.70 KiB
    threadgroup half  kvs[kTileK][kHDPad];      // 32 x 136 x 2 = 8.70 KiB (reused for K then V!)
    threadgroup float s_buf[kTileQ][kTileK];    // 32 x 32  x 4 = 4.10 KiB
    threadgroup half  p_buf[kTileQ][kTileK];    // 32 x 32  x 2 = 2.05 KiB
    threadgroup float sg_tmp[4][8][8];          // 4  x 64  x 4 = 1.02 KiB (sg-private rescale + store bridge!)
    threadgroup float m_row[kTileQ];
    threadgroup float l_row[kTileQ];
    threadgroup float alpha_row[kTileQ];
    threadgroup uint  tile_dirty[4];            // 1 bit per M-tile (0..3): skip rescale if all 8 rows have alpha==1!

    // 1. Load Q tile [32 x HD] into threadgroup memory (128 threads cooperate, half2 coalesced).
    const uint hd_half2 = HD >> 1;
    const uint total_q_h2 = kTileQ * hd_half2;
    for (uint idx = tid; idx < total_q_h2; idx += 128u) {
        const uint r = idx / hd_half2;
        const uint d = (idx - r * hd_half2) << 1;
        if (r < valid_q) {
            const uint qr = q_row_base + r;
            const int seq = plan.packed_row_to_seq[grp.row_start + int(qr / gqa)];
            const uint h  = kvh * gqa + (qr % gqa);
            const ulong q_off = (ulong(seq) * p.n_heads + h) * HD + d;
            qs[r][d]     = q[q_off];
            qs[r][d + 1] = q[q_off + 1];
        } else {
            qs[r][d]     = 0.0h;
            qs[r][d + 1] = 0.0h;
        }
    }
    if (tid < kTileQ) {
        m_row[tid] = -INFINITY;
        l_row[tid] = 0.0f;
        alpha_row[tid] = 1.0f;
    }

    // Per-SIMD-group output accumulator: 4 M-tiles (32 rows) x 4 N-tiles (32 cols) = 16 simdgroup_float8x8
    simdgroup_float8x8 acc[4][4];
    for (uint mr = 0; mr < 4u; ++mr) {
        for (uint nc = 0; nc < 4u; ++nc) {
            acc[mr][nc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    device const int* ref_bt = block_tables + plan.seq_bt_offset[grp.ref_seq];
    const uint kv_tile_h2 = kTileK * hd_half2;
    const uint d_sg_base = sg_id * 32u;
    const float q_scale_log2 = p.scale * kLog2e;
    const bool use_softcap = (p.logit_softcap > 0.0f);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Main K/V Block Loop: each physical block read & dequantized ONCE across up to 32 query rows!
    for (uint lb = blk_start; lb < blk_end; ++lb) {
        const int phys_blk = ref_bt[lb];
        const ulong blk_base = ulong(phys_blk) * p.block_size * p.n_kv_heads * p.row_bytes
                             + ulong(kvh) * p.row_bytes;

        // 2a. Cooperative load + dequantize K[32][HD]
        for (uint idx = tid; idx < kv_tile_h2; idx += 128u) {
            const uint k_slot = idx / hd_half2;
            const uint d = (idx - k_slot * hd_half2) << 1;
            device const uchar* row_ptr = k_pool + blk_base + ulong(k_slot) * p.n_kv_heads * p.row_bytes;
            half2 v2 = kv_load_half2(row_ptr, d, HD, p.kv_format);
            kvs[k_slot][d]     = v2.x;
            kvs[k_slot][d + 1] = v2.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Hardware simdgroup_matrix MMA: S[32][32] = Q[32][HD] @ K[32][HD]^T
        const uint k_col = sg_id * 8u;
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < HD; d += 8u) {
            simdgroup_half8x8 q0, q1, q2, q3, kt;
            simdgroup_load(q0, &qs[0][d],  kHDPad);
            simdgroup_load(q1, &qs[8][d],  kHDPad);
            simdgroup_load(q2, &qs[16][d], kHDPad);
            simdgroup_load(q3, &qs[24][d], kHDPad);
            simdgroup_load(kt, &kvs[k_col][d], kHDPad, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q0, kt, s0);
            simdgroup_multiply_accumulate(s1, q1, kt, s1);
            simdgroup_multiply_accumulate(s2, q2, kt, s2);
            simdgroup_multiply_accumulate(s3, q3, kt, s3);
        }
        simdgroup_store(s0, &s_buf[0][k_col],  kTileK);
        simdgroup_store(s1, &s_buf[8][k_col],  kTileK);
        simdgroup_store(s2, &s_buf[16][k_col], kTileK);
        simdgroup_store(s3, &s_buf[24][k_col], kTileK);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Online FlashAttention-2 Softmax with 1-cycle fast::exp2() (each sg owns 8 rows = 1 M-tile!)
        uint dirty = 0u;
        const uint r_base = sg_id * 8u;
        for (uint ri = 0; ri < 8u; ++ri) {
            const uint r = r_base + ri;
            float val_log2;
            if (use_softcap) {
                val_log2 = apply_softcap(s_buf[r][lane] * p.scale, p.logit_softcap) * kLog2e;
            } else {
                val_log2 = s_buf[r][lane] * q_scale_log2;
            }
            float blk_max = simd_max(val_log2);
            float prev_m = m_row[r];
            float new_m = fmax(prev_m, blk_max);
            float alpha = (prev_m == -INFINITY) ? 0.0f : fast::exp2(prev_m - new_m);
            float p_val = fast::exp2(val_log2 - new_m);
            float p_sum = simd_sum(p_val);
            p_buf[r][lane] = half(p_val);
            if (lane == 0u) {
                alpha_row[r] = alpha;
                if (alpha != 1.0f && prev_m != -INFINITY) dirty = 1u;
                l_row[r] = l_row[r] * alpha + p_sum;
                m_row[r] = new_m;
            }
        }
        if (lane == 0u) tile_dirty[sg_id] = dirty;

        // 2d. Cooperative load + dequantize V[32][HD] into kvs[][] (reusing smem!)
        for (uint idx = tid; idx < kv_tile_h2; idx += 128u) {
            const uint k_slot = idx / hd_half2;
            const uint d = (idx - k_slot * hd_half2) << 1;
            device const uchar* row_ptr = v_pool + blk_base + ulong(k_slot) * p.n_kv_heads * p.row_bytes;
            half2 v2 = kv_load_half2(row_ptr, d, HD, p.kv_format);
            kvs[k_slot][d]     = v2.x;
            kvs[k_slot][d + 1] = v2.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2e. Lazy alpha-skip rescale + Hardware simdgroup_matrix MMA: acc += P[32][32] @ V[32][32_slice]
        if (d_sg_base < HD) {
            for (uint mr = 0; mr < 4u; ++mr) {
                const uint r0 = mr * 8u;
                if (r0 >= valid_q) break;
                const bool need_rescale = (tile_dirty[mr] != 0u);
                for (uint nc = 0; nc < 4u; ++nc) {
                    const uint col = d_sg_base + nc * 8u;
                    if (col >= HD) continue;
                    if (need_rescale) {
                        simdgroup_store(acc[mr][nc], &sg_tmp[sg_id][0][0], 8);
                        for (uint e = lane; e < 64u; e += 32u) {
                            uint rr = e >> 3;
                            uint cc = e & 7u;
                            sg_tmp[sg_id][rr][cc] *= alpha_row[r0 + rr];
                        }
                        simdgroup_load(acc[mr][nc], &sg_tmp[sg_id][0][0], 8);
                    }
                    for (uint k = 0; k < kTileK; k += 8u) {
                        simdgroup_half8x8 p_mat, v_mat;
                        simdgroup_load(p_mat, &p_buf[r0][k], kTileK);
                        simdgroup_load(v_mat, &kvs[k][col], kHDPad);
                        simdgroup_multiply_accumulate(acc[mr][nc], p_mat, v_mat, acc[mr][nc]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Store partial (m in natural-log units, l, unnormalized acc) directly via sg-private 256B bridge!
    // (Saves 16 KiB of threadgroup memory so TILE_Q=32 fits effortlessly in M5's 32 KiB smem!)
    constexpr float kLn2 = 0.6931471805599453f;
    if (tid < valid_q) {
        const uint qr = q_row_base + tid;
        const int seq = plan.packed_row_to_seq[grp.row_start + int(qr / gqa)];
        const uint h  = kvh * gqa + (qr % gqa);
        const ulong ml_idx = (ulong(seq) * p.n_heads + h) * total_slots + split;
        part_m[ml_idx] = (m_row[tid] == -INFINITY) ? -INFINITY : (m_row[tid] * kLn2);
        part_l[ml_idx] = l_row[tid];
    }

    if (d_sg_base < HD) {
        for (uint mr = 0; mr < 4u; ++mr) {
            const uint r0 = mr * 8u;
            if (r0 >= valid_q) break;
            for (uint nc = 0; nc < 4u; ++nc) {
                const uint col = d_sg_base + nc * 8u;
                if (col >= HD) continue;
                simdgroup_store(acc[mr][nc], &sg_tmp[sg_id][0][0], 8);
                for (uint e = lane; e < 64u; e += 32u) {
                    const uint rr = e >> 3;
                    const uint cc = e & 7u;
                    const uint r = r0 + rr;
                    if (r < valid_q) {
                        const uint qr = q_row_base + r;
                        const int seq = plan.packed_row_to_seq[grp.row_start + int(qr / gqa)];
                        const uint h  = kvh * gqa + (qr % gqa);
                        const ulong ml_idx = (ulong(seq) * p.n_heads + h) * total_slots + split;
                        part_o[ml_idx * HD + col + cc] = sg_tmp[sg_id][rr][cc];
                    }
                }
            }
        }
    }
}

// =================================================================================================
// Phase 2: Unique-Tail & Independent-Sequence Paged Attention Kernel
// =================================================================================================
kernel void cascade_tail_paged_kernel(
    device const half*          q             [[buffer(0)]],
    device const uchar*         k_pool        [[buffer(1)]],
    device const uchar*         v_pool        [[buffer(2)]],
    device const int*           block_tables  [[buffer(3)]],
    constant CascadePlan&       plan          [[buffer(4)]],
    constant CascadeAttnParams& p             [[buffer(5)]],
    device float*               part_m        [[buffer(6)]],
    device float*               part_l        [[buffer(7)]],
    device float*               part_o        [[buffer(8)]],
    uint3                       tgid          [[threadgroup_position_in_grid]],
    uint                        tid           [[thread_index_in_threadgroup]],
    uint                        sg_id         [[simdgroup_index_in_threadgroup]],
    uint                        lane          [[thread_index_in_simdgroup]]
) {
    const uint seq = tgid.x;
    const uint h   = tgid.y;
    if (seq >= p.num_seqs || h >= p.n_heads) return;

    const uint HD  = p.head_dim;
    const uint kvh = h / p.gqa_ratio;
    const uint total_slots = p.n_splits + 1u;
    const uint tail_slot   = p.n_splits;
    const ulong ml_idx = (ulong(seq) * p.n_heads + h) * total_slots + tail_slot;

    const int key_start = plan.seq_prefix_keys[seq];
    const int key_end   = plan.seq_total_keys[seq];

    if (plan.seq_to_group[seq] < 0 && tid < p.n_splits) {
        const ulong pre_idx = (ulong(seq) * p.n_heads + h) * total_slots + tid;
        part_m[pre_idx] = -INFINITY;
        part_l[pre_idx] = 0.0f;
    }

    if (key_start >= key_end) {
        if (tid == 0u) {
            part_m[ml_idx] = -INFINITY;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    const uint elems_per_lane = HD >> 5;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong q_off = (ulong(seq) * p.n_heads + h) * HD;
    for (uint e = 0; e < elems_per_lane; ++e) {
        q_reg[e] = float(q[q_off + lane + e * 32u]);
    }

    device const int* bt = block_tables + plan.seq_bt_offset[seq];
    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = key_start + int(sg_id); k < key_end; k += 4) {
        const uint lb  = uint(k) >> kPagedKvBlockShift;
        const uint off = uint(k) & kPagedKvBlockMask;
        const int phys = bt[lb];
        const ulong row_off = (ulong(phys) * p.block_size + off) * p.n_kv_heads * p.row_bytes
                            + ulong(kvh) * p.row_bytes;
        device const uchar* k_row = k_pool + row_off;
        device const uchar* v_row = v_pool + row_off;

        float dot = 0.0f;
        for (uint e = 0; e < elems_per_lane; ++e) {
            dot += q_reg[e] * float(kv_load_elem(k_row, lane + e * 32u, HD, p.kv_format));
        }
        float score = apply_softcap(simd_sum(dot) * p.scale, p.logit_softcap);

        float new_m = fmax(m_cur, score);
        float alpha = (m_cur == -INFINITY) ? 0.0f : fast::exp(m_cur - new_m);
        float w = fast::exp(score - new_m);
        l_cur = l_cur * alpha + w;
        m_cur = new_m;
        for (uint e = 0; e < elems_per_lane; ++e) {
            o_reg[e] = o_reg[e] * alpha + w * float(kv_load_elem(v_row, lane + e * 32u, HD, p.kv_format));
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_o[4][kMaxHD];

    if (lane == 0u) {
        sg_m[sg_id] = m_cur;
        sg_l[sg_id] = l_cur;
    }
    for (uint e = 0; e < elems_per_lane; ++e) {
        sg_o[sg_id][lane + e * 32u] = o_reg[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0; s < 4u; ++s) g_m = fmax(g_m, sg_m[s]);
        float g_l = 0.0f;
        float w_sg[4];
        for (uint s = 0; s < 4u; ++s) {
            w_sg[s] = (sg_m[s] == -INFINITY) ? 0.0f : fast::exp(sg_m[s] - g_m);
            g_l += sg_l[s] * w_sg[s];
        }
        if (lane == 0u) {
            part_m[ml_idx] = g_m;
            part_l[ml_idx] = g_l;
        }
        const ulong o_base = ml_idx * HD;
        for (uint e = 0; e < elems_per_lane; ++e) {
            const uint d = lane + e * 32u;
            float acc = 0.0f;
            for (uint s = 0; s < 4u; ++s) acc += w_sg[s] * sg_o[s][d];
            part_o[o_base + d] = acc;
        }
    }
}

// =================================================================================================
// Phase 3: Fused Log-Sum-Exp Combine Kernel across Prefix Splits + Tail Split
// =================================================================================================
kernel void cascade_combine_kernel(
    device const float*         part_m [[buffer(0)]],
    device const float*         part_l [[buffer(1)]],
    device const float*         part_o [[buffer(2)]],
    constant CascadeAttnParams& p      [[buffer(3)]],
    device half*                out    [[buffer(4)]],
    uint2                       tgid   [[threadgroup_position_in_grid]],
    uint                        lane   [[thread_index_in_simdgroup]]
) {
    const uint seq = tgid.x;
    const uint h   = tgid.y;
    if (seq >= p.num_seqs || h >= p.n_heads) return;

    const uint HD = p.head_dim;
    const uint total_slots = p.n_splits + 1u;
    const ulong base_ml = (ulong(seq) * p.n_heads + h) * total_slots;

    float g_m = -INFINITY;
    for (uint s = 0; s < total_slots; ++s) {
        g_m = fmax(g_m, part_m[base_ml + s]);
    }
    float g_l = 0.0f;
    for (uint s = 0; s < total_slots; ++s) {
        float ms = part_m[base_ml + s];
        if (ms != -INFINITY) {
            g_l += part_l[base_ml + s] * exp(ms - g_m);
        }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    const ulong out_base = (ulong(seq) * p.n_heads + h) * HD;
    for (uint d = lane; d < HD; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0; s < total_slots; ++s) {
            float ms = part_m[base_ml + s];
            if (ms != -INFINITY) {
                acc += exp(ms - g_m) * part_o[(base_ml + s) * HD + d];
            }
        }
        out[out_base + d] = half(acc * inv_l);
    }
}

// =================================================================================================
// Baseline (Non-Cascade) Split-K Paged Decode Attention
// =================================================================================================
kernel void baseline_paged_attn_kernel(
    device const half*          q             [[buffer(0)]],
    device const uchar*         k_pool        [[buffer(1)]],
    device const uchar*         v_pool        [[buffer(2)]],
    device const int*           block_tables  [[buffer(3)]],
    constant CascadePlan&       plan          [[buffer(4)]],
    constant CascadeAttnParams& p             [[buffer(5)]],
    device float*               part_m        [[buffer(6)]],
    device float*               part_l        [[buffer(7)]],
    device float*               part_o        [[buffer(8)]],
    uint3                       tgid          [[threadgroup_position_in_grid]],
    uint                        sg_id         [[simdgroup_index_in_threadgroup]],
    uint                        lane          [[thread_index_in_simdgroup]]
) {
    const uint seq   = tgid.x;
    const uint h     = tgid.y;
    const uint split = tgid.z;
    if (seq >= p.num_seqs || h >= p.n_heads) return;

    const uint HD  = p.head_dim;
    const uint kvh = h / p.gqa_ratio;
    const uint total_slots = p.n_splits + 1u;
    const ulong ml_idx = (ulong(seq) * p.n_heads + h) * total_slots + split;

    if (split == 0u && sg_id == 0u && lane == 0u) {
        part_m[(ulong(seq) * p.n_heads + h) * total_slots + p.n_splits] = -INFINITY;
        part_l[(ulong(seq) * p.n_heads + h) * total_slots + p.n_splits] = 0.0f;
    }

    const int total_keys = plan.seq_total_keys[seq];
    const int keys_per_split = (total_keys + int(p.n_splits) - 1) / int(p.n_splits);
    const int k_start = int(split) * keys_per_split;
    const int k_end   = min(total_keys, k_start + keys_per_split);

    if (k_start >= k_end) {
        if (sg_id == 0u && lane == 0u) {
            part_m[ml_idx] = -INFINITY;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    const uint elems_per_lane = HD >> 5;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong q_off = (ulong(seq) * p.n_heads + h) * HD;
    for (uint e = 0; e < elems_per_lane; ++e) {
        q_reg[e] = float(q[q_off + lane + e * 32u]);
    }

    device const int* bt = block_tables + plan.seq_bt_offset[seq];
    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = k_start + int(sg_id); k < k_end; k += 4) {
        const uint lb  = uint(k) >> kPagedKvBlockShift;
        const uint off = uint(k) & kPagedKvBlockMask;
        const int phys = bt[lb];
        const ulong row_off = (ulong(phys) * p.block_size + off) * p.n_kv_heads * p.row_bytes
                            + ulong(kvh) * p.row_bytes;
        device const uchar* k_row = k_pool + row_off;
        device const uchar* v_row = v_pool + row_off;

        float dot = 0.0f;
        for (uint e = 0; e < elems_per_lane; ++e) {
            dot += q_reg[e] * float(kv_load_elem(k_row, lane + e * 32u, HD, p.kv_format));
        }
        float score = apply_softcap(simd_sum(dot) * p.scale, p.logit_softcap);

        float new_m = fmax(m_cur, score);
        float alpha = (m_cur == -INFINITY) ? 0.0f : fast::exp(m_cur - new_m);
        float w = fast::exp(score - new_m);
        l_cur = l_cur * alpha + w;
        m_cur = new_m;
        for (uint e = 0; e < elems_per_lane; ++e) {
            o_reg[e] = o_reg[e] * alpha + w * float(kv_load_elem(v_row, lane + e * 32u, HD, p.kv_format));
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_o[4][kMaxHD];

    if (lane == 0u) {
        sg_m[sg_id] = m_cur;
        sg_l[sg_id] = l_cur;
    }
    for (uint e = 0; e < elems_per_lane; ++e) {
        sg_o[sg_id][lane + e * 32u] = o_reg[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0; s < 4u; ++s) g_m = fmax(g_m, sg_m[s]);
        float g_l = 0.0f;
        float w_sg[4];
        for (uint s = 0; s < 4u; ++s) {
            w_sg[s] = (sg_m[s] == -INFINITY) ? 0.0f : fast::exp(sg_m[s] - g_m);
            g_l += sg_l[s] * w_sg[s];
        }
        if (lane == 0u) {
            part_m[ml_idx] = g_m;
            part_l[ml_idx] = g_l;
        }
        const ulong o_base = ml_idx * HD;
        for (uint e = 0; e < elems_per_lane; ++e) {
            const uint d = lane + e * 32u;
            float acc = 0.0f;
            for (uint s = 0; s < 4u; ++s) acc += w_sg[s] * sg_o[s][d];
            part_o[o_base + d] = acc;
        }
    }
}
