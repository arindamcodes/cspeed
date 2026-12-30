// include/cspeed_metal/kernels_abi.hpp
// Shared C++20 <-> Metal Shading Language (MSL 3.2 / 4.0) ABI structures.
// Layout-identical on Apple M5 Unified Memory (zero-copy MTLResourceStorageModeShared).
#pragma once

#include <cstdint>

namespace cspeed_metal {

constexpr int32_t kPagedKvBlockSize  = 32;
constexpr int32_t kPagedKvBlockShift = 5;
constexpr int32_t kPagedKvBlockMask  = kPagedKvBlockSize - 1;

constexpr int32_t kMaxCascadeGroups  = 8;
constexpr int32_t kMaxBatchSeqs      = 64;
constexpr int32_t kMaxCascadeTiles   = 512;
constexpr int32_t kMaxExperts        = 256;

/// Physical KV cache storage precision modes (ported from cspeed Blackwell CUDA).
enum class KvFormat : uint32_t {
    FP16  = 0,  ///< 2 bytes/elem (full precision baseline)
    INT8  = 1,  ///< 1 byte/elem + 1 fp16 scale per 32 elems (2x capacity)
    NVFP4 = 2,  ///< 4-bit E2M1 packed + 1 fp16 scale per 16 elems (~3.56x capacity)
};

/// Bytes per single KV head row (head_dim elements) for each KvFormat.
inline constexpr uint32_t kv_row_bytes(KvFormat fmt, uint32_t head_dim) {
    switch (fmt) {
        case KvFormat::FP16:  return head_dim * 2u;
        case KvFormat::INT8:  return head_dim + (head_dim / 32u) * 2u;
        case KvFormat::NVFP4: return (head_dim / 2u) + (head_dim / 16u) * 2u;
    }
    return head_dim * 2u;
}

/// One shared-prefix family inside a multi-family CascadePlan.
struct alignas(16) CascadeGroup {
    int32_t row_start;          ///< Starting query row index in packed cascade Q
    int32_t num_rows;           ///< Number of query rows in this family
    int32_t ref_seq;            ///< Leader sequence index whose block_table supplies shared blocks
    int32_t shared_prefix_keys; ///< Number of shared prefix keys (multiple of 32)
};

/// Device-resident Multi-Family Shared-Prefix Cascade Plan (unified memory, 0 copy).
struct alignas(16) CascadePlan {
    int32_t n_groups;
    int32_t total_tiles;
    int32_t n_independent;
    int32_t total_seqs;
    CascadeGroup groups[kMaxCascadeGroups];
    int32_t seq_to_group[kMaxBatchSeqs];     ///< -1 if independent, else [0..n_groups)
    int32_t seq_prefix_keys[kMaxBatchSeqs];  ///< Shared prefix length handled by Phase 1
    int32_t seq_total_keys[kMaxBatchSeqs];   ///< Full sequence length (prefix + unique tail)
    int32_t seq_bt_offset[kMaxBatchSeqs];    ///< Offset into flat block_tables buffer
    int32_t group_tile_offset[kMaxCascadeGroups + 1];
    int32_t tile_to_group[kMaxCascadeTiles];
    int32_t tile_local_idx[kMaxCascadeTiles];
    int32_t packed_row_to_seq[kMaxBatchSeqs]; ///< Maps packed row r -> original seq slot
};

/// Parameters passed to Cascade Paged Attention Phase 1 (Shared Prefix) & Phase 2 (Unique Tail).
struct alignas(16) CascadeAttnParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t gqa_ratio;         ///< n_heads / n_kv_heads
    uint32_t kv_format;         ///< KvFormat
    uint32_t block_size;        ///< 32
    uint32_t row_bytes;         ///< kv_row_bytes(kv_format, head_dim)
    uint32_t num_seqs;
    uint32_t max_blocks_per_seq;
    uint32_t n_splits;          ///< Split-K partitions for long prefix / tail
    float    scale;             ///< 1 / sqrt(head_dim)
    float    logit_softcap;     ///< 0.0f if disabled (Inkling-2 uses softcap where configured)
};

/// Parameters for KV Quantize + Paged Scatter kernel.
struct alignas(16) KvScatterParams {
    uint32_t n_tokens;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t kv_format;
    uint32_t block_size;
    uint32_t row_bytes;
    uint32_t max_blocks_per_seq;
    uint32_t _pad;
};

/// Compact GPU Expert Tile Descriptor (DeepGEMM / cspeed expert_tile.cuh port).
struct alignas(8) ExpertTileDesc {
    uint32_t expert_id;
    uint32_t tile_start;        ///< Start index in sorted token-expert pairs
    uint32_t tile_len;          ///< Number of pairs in this tile (<= TT)
    uint32_t tile_idx;          ///< Local tile index within this expert
};

/// Parameters for Fused Inkling-2 MoE Weighted Sum + Short-Conv Ring + Residual Finish.
struct alignas(16) MoeConvFinishParams {
    uint32_t n_rows;
    uint32_t width;             ///< Hidden dimension (e.g. 2048 / 3072)
    uint32_t top_k;             ///< Active experts per token
    uint32_t conv_len;          ///< Short-conv kernel width (e.g. 4)
    uint32_t conv_ring;         ///< Ring buffer capacity (power of 2)
    float    inv_sqrt_conv_p1;  ///< rsqrt(conv_len + 1)
    uint32_t _pad0;
    uint32_t _pad1;
};

/// Parameters for Apple M5 Metal 4 MPP Neural Accelerator GEMM / Quantized GEMM.
struct alignas(16) MppGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t group_size;        ///< Quantization group size (32 or 64)
    uint32_t quant_bits;        ///< 16 (fp16), 8 (int8), or 4 (nvfp4/int4)
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

}  // namespace cspeed_metal
