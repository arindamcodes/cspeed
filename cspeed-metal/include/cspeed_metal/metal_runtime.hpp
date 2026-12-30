// include/cspeed_metal/metal_runtime.hpp
// Native Apple Silicon M5 (applegpu_g17g) Metal C++ / Objective-C++ Runtime.
// - Unified Memory zero-copy MTLBuffer pool (MTLResourceStorageModeShared)
// - Runtime MSL 3.2 / Metal 4.0 shader compilation with MTLBinaryArchive disk cache
// - Metal Performance Primitives (MPP) Neural Accelerator GEMM pipeline detection
// - Non-blocking async command buffer batching with GPU-side MTLEvent / GPU timestamp profiling
#pragma once

#include "cspeed_metal/kernels_abi.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cspeed_metal {

struct MetalDeviceCaps {
    std::string name;
    std::string architecture;
    uint64_t recommended_working_set_bytes = 0;
    uint64_t max_buffer_length = 0;
    uint32_t max_threads_per_threadgroup = 0;
    uint32_t simd_width = 32;
    bool has_unified_memory = false;
    bool supports_metal4 = false;
    bool supports_mpp_matmul = false;
    bool supports_bfloat16 = false;
};

struct KernelBenchResult {
    double gpu_ms = 0.0;
    double wall_ms = 0.0;
    double achieved_tflops = 0.0;
    double achieved_gbps = 0.0;
    std::string backend;
};

/// Opaque handle to a zero-copy Apple Silicon Unified Memory MTLBuffer.
struct UnifiedBuffer {
    void* ptr = nullptr;       ///< CPU-accessible pointer (coherent with GPU after commit/wait)
    size_t bytes = 0;
    void* mtl_buffer = nullptr; ///< Retained id<MTLBuffer> (managed by MetalRuntime)
    int32_t id = -1;
};

class MetalRuntime {
public:
    explicit MetalRuntime(const std::string& shader_dir, const std::string& archive_path = "");
    ~MetalRuntime();

    MetalRuntime(const MetalRuntime&) = delete;
    MetalRuntime& operator=(const MetalRuntime&) = delete;

    const MetalDeviceCaps& caps() const;

    /// Allocate a zero-copy page-aligned unified memory buffer shared between CPU & M5 GPU.
    UnifiedBuffer alloc_unified(size_t bytes);
    void free_unified(UnifiedBuffer& buf);

    /// Ensure all pending GPU command buffers have completed.
    void synchronize();

    /// Execute Paged KV Scatter + On-the-Fly Quantization (FP16 -> FP16 / INT8 / NVFP4-E2M1).
    /// Returns GPU kernel execution time in milliseconds (from Metal GPU timestamps).
    double dispatch_kv_scatter(const UnifiedBuffer& k_in_fp16,
                               const UnifiedBuffer& v_in_fp16,
                               const UnifiedBuffer& slot_mapping,
                               const UnifiedBuffer& k_pool,
                               const UnifiedBuffer& v_pool,
                               const KvScatterParams& params,
                               bool wait = true);

    /// Execute Copy-on-Write Physical KV Block Copy on GPU (for all layers in parallel).
    double dispatch_cow_copy(const UnifiedBuffer& k_pool,
                             const UnifiedBuffer& v_pool,
                             const std::vector<int32_t>& src_blocks,
                             const std::vector<int32_t>& dst_blocks,
                             uint32_t n_kv_heads,
                             uint32_t block_size,
                             uint32_t row_bytes,
                             bool wait = true);

    /// Execute Multi-Family Shared-Prefix Cascade Paged Decode Attention:
    ///   Phase 1: Shared-prefix FlashAttention-2 simdgroup_matrix pass (reads shared KV ONCE!)
    ///   Phase 2: Unique-tail split-K paged attention pass
    ///   Phase 3: Fused LSE log-sum-exp combine (+ optional attention sink & sigmoid gate)
    /// All 3 phases are encoded into a SINGLE Metal command buffer with GPU-side memory barriers
    /// (zero host synchronization between phases!).
    double dispatch_cascade_attention(const UnifiedBuffer& q_fp16,
                                      const UnifiedBuffer& k_pool,
                                      const UnifiedBuffer& v_pool,
                                      const UnifiedBuffer& block_tables,
                                      const CascadePlan& plan,
                                      const CascadeAttnParams& params,
                                      const UnifiedBuffer& out_fp16,
                                      bool wait = true);

    /// Execute baseline (non-cascade) per-sequence paged decode attention for apples-to-apples benchmarking.
    double dispatch_baseline_paged_attention(const UnifiedBuffer& q_fp16,
                                             const UnifiedBuffer& k_pool,
                                             const UnifiedBuffer& v_pool,
                                             const UnifiedBuffer& block_tables,
                                             const CascadePlan& plan,
                                             const CascadeAttnParams& params,
                                             const UnifiedBuffer& out_fp16,
                                             bool wait = true);

    /// DeepGEMM / cspeed Single-SIMD-Group GPU Expert Tile Descriptor Builder.
    /// Builds compact O(1) tile-to-expert descriptors on GPU from expert counts.
    double dispatch_build_expert_tiles(const UnifiedBuffer& expert_counts,
                                       const UnifiedBuffer& expert_offsets,
                                       const UnifiedBuffer& tile_descs,
                                       const UnifiedBuffer& total_tiles_out,
                                       uint32_t n_experts,
                                       uint32_t tile_tokens,
                                       bool wait = true);

    /// Fused Inkling-2-Mini MoE Weighted Expert Sum + Short-Conv Ring Update + Scaled Residual.
    double dispatch_moe_conv_finish(const UnifiedBuffer& expert_rows_fp32,
                                    const UnifiedBuffer& routing_weights_fp32,
                                    const UnifiedBuffer& conv_taps_fp32,
                                    const UnifiedBuffer& conv_ring_fp32,
                                    const UnifiedBuffer& resid_fp32,
                                    const UnifiedBuffer& positions_i32,
                                    const UnifiedBuffer& out_fp32,
                                    const MoeConvFinishParams& params,
                                    bool wait = true);

    /// Apple M5 Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`) GEMM benchmark & dispatch.
    /// Automatically uses M5 MPP Neural Accelerators if available, else simdgroup_matrix fallback.
    KernelBenchResult dispatch_m5_gemm(const UnifiedBuffer& A,
                                       const UnifiedBuffer& B,
                                       const UnifiedBuffer& scales_B,
                                       const UnifiedBuffer& C,
                                       const MppGemmParams& params,
                                       int warmup = 3,
                                       int iters = 20);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cspeed_metal
