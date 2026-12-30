// shaders/cspeed_common.metal
// Shared Metal Shading Language (MSL 3.2 / Metal 4.0) ABI + branchless NVFP4-E2M1 & INT8 KV codecs
// tuned for Apple Silicon M5 (applegpu_g17g, 32-lane SIMD groups, unified memory).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant constexpr uint kPagedKvBlockSize  = 32;
constant constexpr uint kPagedKvBlockShift = 5;
constant constexpr uint kPagedKvBlockMask  = 31;

constant constexpr int kMaxCascadeGroups   = 8;
constant constexpr int kMaxBatchSeqs       = 64;
constant constexpr int kMaxCascadeTiles    = 512;

constant constexpr uint KV_FMT_FP16  = 0;
constant constexpr uint KV_FMT_INT8  = 1;
constant constexpr uint KV_FMT_NVFP4 = 2;

// Exact E2M1 FP4 decode lookup table (constant address space -> 1-cycle broadcast across SIMD group).
constant half kE2M1Lut[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

struct CascadeGroup {
    int row_start;
    int num_rows;
    int ref_seq;
    int shared_prefix_keys;
};

struct CascadePlan {
    int n_groups;
    int total_tiles;
    int n_independent;
    int total_seqs;
    CascadeGroup groups[kMaxCascadeGroups];
    int seq_to_group[kMaxBatchSeqs];
    int seq_prefix_keys[kMaxBatchSeqs];
    int seq_total_keys[kMaxBatchSeqs];
    int seq_bt_offset[kMaxBatchSeqs];
    int group_tile_offset[kMaxCascadeGroups + 1];
    int tile_to_group[kMaxCascadeTiles];
    int tile_local_idx[kMaxCascadeTiles];
    int packed_row_to_seq[kMaxBatchSeqs];
};

struct CascadeAttnParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  gqa_ratio;
    uint  kv_format;
    uint  block_size;
    uint  row_bytes;
    uint  num_seqs;
    uint  max_blocks_per_seq;
    uint  n_splits;
    float scale;
    float logit_softcap;
};

struct KvScatterParams {
    uint n_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint kv_format;
    uint block_size;
    uint row_bytes;
    uint max_blocks_per_seq;
    uint _pad;
};

struct ExpertTileDesc {
    uint expert_id;
    uint tile_start;
    uint tile_len;
    uint tile_idx;
};

struct MoeConvFinishParams {
    uint  n_rows;
    uint  width;
    uint  top_k;
    uint  conv_len;
    uint  conv_ring;
    float inv_sqrt_conv_p1;
    uint  _pad0;
    uint  _pad1;
};

struct MppGemmParams {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint quant_bits;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Branchless FP32 -> 4-bit E2M1 quantization (nearest representable in {0, 0.5, 1, 1.5, 2, 3, 4, 6}).
inline uchar quantize_e2m1_scalar(float x) {
    uchar sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabs(x);
    // Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    // {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
    uchar mag = uchar(ax >= 0.25f)
              + uchar(ax >= 0.75f)
              + uchar(ax >= 1.25f)
              + uchar(ax >= 1.75f)
              + uchar(ax >= 2.50f)
              + uchar(ax >= 3.50f)
              + uchar(ax >= 5.00f);
    return sign | mag;
}

// Decode one element `d` from a physical KV row pointer (FP16 / INT8 / NVFP4).
inline half kv_load_elem(device const uchar* row_ptr, uint d, uint head_dim, uint kv_format) {
    if (kv_format == KV_FMT_FP16) {
        return reinterpret_cast<device const half*>(row_ptr)[d];
    } else if (kv_format == KV_FMT_INT8) {
        char q = reinterpret_cast<device const char*>(row_ptr)[d];
        half sc = reinterpret_cast<device const half*>(row_ptr + head_dim)[d >> 5];
        return half(q) * sc;
    } else {
        // NVFP4: head_dim/2 packed bytes followed by head_dim/16 fp16 scales
        uchar packed = row_ptr[d >> 1];
        uchar nib = (d & 1u) ? (packed >> 4) : (packed & 0x0Fu);
        half sc = reinterpret_cast<device const half*>(row_ptr + (head_dim >> 1))[d >> 4];
        return kE2M1Lut[nib] * sc;
    }
}

// Fast decode of 2 adjacent elements (d, d+1) where d is even.
inline half2 kv_load_half2(device const uchar* row_ptr, uint d, uint head_dim, uint kv_format) {
    if (kv_format == KV_FMT_FP16) {
        return reinterpret_cast<device const half2*>(row_ptr)[d >> 1];
    } else if (kv_format == KV_FMT_INT8) {
        char2 q = reinterpret_cast<device const char2*>(row_ptr)[d >> 1];
        half sc = reinterpret_cast<device const half*>(row_ptr + head_dim)[d >> 5];
        return half2(half(q.x), half(q.y)) * sc;
    } else {
        uchar packed = row_ptr[d >> 1];
        half sc = reinterpret_cast<device const half*>(row_ptr + (head_dim >> 1))[d >> 4];
        return half2(kE2M1Lut[packed & 0x0Fu], kE2M1Lut[packed >> 4]) * sc;
    }
}
