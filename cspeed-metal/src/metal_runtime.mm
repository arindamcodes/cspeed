// src/metal_runtime.mm
// Native Apple M5 (applegpu_g17g) Metal C++ / Objective-C++ Runtime Engine.
// Compiles MSL 4.0 / 3.2 shaders with MetalPerformancePrimitives (MPP) Neural Accelerator support,
// zero-copy Unified Memory MTLBuffer arena, single-command-buffer 3-phase Cascade encoding,
// and hardware GPU timestamp profiling.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "cspeed_metal/metal_runtime.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace cspeed_metal {

namespace {

std::string read_text_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cspeed-metal: failed to open shader file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Inline `#include "cspeed_common.metal"` so runtime newLibraryWithSource compiles cleanly without VFS hooks.
std::string load_shader_with_common(const std::string& shader_dir, const std::string& filename) {
    std::string common = read_text_file(shader_dir + "/cspeed_common.metal");
    std::string src = read_text_file(shader_dir + "/" + filename);
    const std::string inc = "#include \"cspeed_common.metal\"";
    size_t pos = src.find(inc);
    if (pos != std::string::npos) {
        // Strip duplicate #include <metal_stdlib> / <metal_simdgroup_matrix> from common if already in src
        src.replace(pos, inc.size(), "\n// --- inlined cspeed_common.metal ---\n" + common + "\n");
    }
    return src;
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name) {
    @autoreleasepool {
        NSString* name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            throw std::runtime_error(std::string("cspeed-metal: Metal function not found: ") + fn_name);
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error(std::string("cspeed-metal: pipeline error for ") + fn_name + ": " + msg);
        }
        return pso;
    }
}

id<MTLLibrary> compile_msl(id<MTLDevice> dev, const std::string& src, bool try_metal4, bool& used_metal4) {
    @autoreleasepool {
        NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        used_metal4 = false;
        if (try_metal4) {
#if defined(MTLLanguageVersion4_0) || __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                opts.languageVersion = MTLLanguageVersion4_0;
                used_metal4 = true;
            } else {
                opts.languageVersion = MTLLanguageVersion3_2;
            }
#else
            opts.languageVersion = MTLLanguageVersion3_2;
#endif
        } else {
            opts.languageVersion = MTLLanguageVersion3_2;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
        if (!lib && used_metal4) {
            std::string m4_err = err ? [[err localizedDescription] UTF8String] : "unknown";
            std::fprintf(stderr, "[cspeed-metal] Metal 4.0 compile note: %s\n", m4_err.c_str());
            // Clean fallback to MSL 3.2 if Metal 4 compile fails
            opts.languageVersion = MTLLanguageVersion3_2;
            used_metal4 = false;
            err = nil;
            lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
        }
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
            throw std::runtime_error("cspeed-metal: MSL compile failed:\n" + msg);
        }
        return lib;
    }
}

double cmd_gpu_ms(id<MTLCommandBuffer> cb) {
    double dt = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    return dt > 0.0 ? dt : 0.0;
}

}  // namespace

struct MetalRuntime::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    MetalDeviceCaps caps;

    id<MTLComputePipelineState> pso_kv_scatter = nil;
    id<MTLComputePipelineState> pso_kv_cow = nil;
    id<MTLComputePipelineState> pso_cascade_prefix = nil;
    id<MTLComputePipelineState> pso_cascade_tail = nil;
    id<MTLComputePipelineState> pso_cascade_combine = nil;
    id<MTLComputePipelineState> pso_baseline_paged = nil;
    id<MTLComputePipelineState> pso_build_expert_tiles = nil;
    id<MTLComputePipelineState> pso_moe_conv_finish = nil;
    id<MTLComputePipelineState> pso_mpp_gemm_fp16 = nil;
    id<MTLComputePipelineState> pso_mpp_gemm_w8a16 = nil;
    id<MTLComputePipelineState> pso_simd_gemm_w4a16 = nil;

    // Persistent scratch buffers for Cascade partial LSE reduction (zero alloc during decode!)
    id<MTLBuffer> scratch_part_m = nil;
    id<MTLBuffer> scratch_part_l = nil;
    id<MTLBuffer> scratch_part_o = nil;
    size_t scratch_ml_cap = 0;
    size_t scratch_o_cap = 0;

    // Persistent unified buffer for CascadePlan
    id<MTLBuffer> plan_buf = nil;

    // Track allocated UnifiedBuffers by ID
    int32_t next_buf_id = 1;
    std::unordered_map<int32_t, id<MTLBuffer>> owned_bufs;

    id<MTLCommandBuffer> last_cmd = nil;

    void ensure_cascade_scratch(size_t ml_elems, size_t o_elems) {
        if (ml_elems > scratch_ml_cap) {
            scratch_ml_cap = ml_elems * 2;
            scratch_part_m = [dev newBufferWithLength:scratch_ml_cap * sizeof(float)
                                              options:MTLResourceStorageModePrivate];
            scratch_part_l = [dev newBufferWithLength:scratch_ml_cap * sizeof(float)
                                              options:MTLResourceStorageModePrivate];
        }
        if (o_elems > scratch_o_cap) {
            scratch_o_cap = o_elems * 2;
            scratch_part_o = [dev newBufferWithLength:scratch_o_cap * sizeof(float)
                                              options:MTLResourceStorageModePrivate];
        }
    }
};

MetalRuntime::MetalRuntime(const std::string& shader_dir, const std::string& archive_path)
    : impl_(std::make_unique<Impl>()) {
    (void)archive_path;
    @autoreleasepool {
        impl_->dev = MTLCreateSystemDefaultDevice();
        if (!impl_->dev) {
            throw std::runtime_error("cspeed-metal: MTLCreateSystemDefaultDevice() returned nil (no Metal GPU)");
        }
        impl_->queue = [impl_->dev newCommandQueue];
        if (!impl_->queue) {
            throw std::runtime_error("cspeed-metal: failed to create MTLCommandQueue");
        }

        impl_->caps.name = [[impl_->dev name] UTF8String];
        impl_->caps.architecture = [[[impl_->dev architecture] name] UTF8String];
        impl_->caps.recommended_working_set_bytes = [impl_->dev recommendedMaxWorkingSetSize];
        impl_->caps.max_buffer_length = [impl_->dev maxBufferLength];
        impl_->caps.max_threads_per_threadgroup =
            static_cast<uint32_t>([impl_->dev maxThreadsPerThreadgroup].width);
        impl_->caps.has_unified_memory = [impl_->dev hasUnifiedMemory];
        impl_->caps.supports_bfloat16 = [impl_->dev supportsFamily:MTLGPUFamilyApple9];

        bool m4 = false;
        // 1. Compile KV cache ops
        id<MTLLibrary> lib_kv = compile_msl(impl_->dev, load_shader_with_common(shader_dir, "kv_cache_ops.metal"), false, m4);
        impl_->pso_kv_scatter = make_pipeline(impl_->dev, lib_kv, "kv_quant_scatter_kernel");
        impl_->pso_kv_cow     = make_pipeline(impl_->dev, lib_kv, "kv_cow_copy_blocks_kernel");

        // 2. Compile Multi-Family Cascade Paged Attention
        id<MTLLibrary> lib_attn = compile_msl(impl_->dev, load_shader_with_common(shader_dir, "cascade_paged_attn.metal"), false, m4);
        impl_->pso_cascade_prefix  = make_pipeline(impl_->dev, lib_attn, "cascade_prefix_simdgroup_kernel");
        impl_->pso_cascade_tail    = make_pipeline(impl_->dev, lib_attn, "cascade_tail_paged_kernel");
        impl_->pso_cascade_combine = make_pipeline(impl_->dev, lib_attn, "cascade_combine_kernel");
        impl_->pso_baseline_paged  = make_pipeline(impl_->dev, lib_attn, "baseline_paged_attn_kernel");

        // 3. Compile MoE Tile Scheduler + Fused Short-Conv Residual Finish
        id<MTLLibrary> lib_moe = compile_msl(impl_->dev, load_shader_with_common(shader_dir, "moe_tile_scheduler.metal"), false, m4);
        impl_->pso_build_expert_tiles = make_pipeline(impl_->dev, lib_moe, "build_expert_tiles_kernel");
        impl_->pso_moe_conv_finish    = make_pipeline(impl_->dev, lib_moe, "fused_moe_conv_finish_kernel");

        // 4. Compile Apple M5 Metal 4 MPP Neural Accelerator GEMM + W4A16 simdgroup GEMM
        bool used_m4 = false;
        id<MTLLibrary> lib_gemm = compile_msl(impl_->dev, load_shader_with_common(shader_dir, "m5_mpp_gemm.metal"), true, used_m4);
        impl_->caps.supports_metal4 = used_m4;
        impl_->pso_simd_gemm_w4a16 = make_pipeline(impl_->dev, lib_gemm, "m5_simd_gemm_w4a16_kernel");
        if (used_m4) {
            try {
                impl_->pso_mpp_gemm_fp16  = make_pipeline(impl_->dev, lib_gemm, "m5_mpp_gemm_fp16_kernel");
                impl_->pso_mpp_gemm_w8a16 = make_pipeline(impl_->dev, lib_gemm, "m5_mpp_gemm_w8a16_kernel");
                impl_->caps.supports_mpp_matmul = (impl_->pso_mpp_gemm_fp16 != nil);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cspeed-metal] MPP pipeline note: %s (using simdgroup_matrix fallback)\n", e.what());
                impl_->caps.supports_mpp_matmul = false;
            }
        }

        impl_->plan_buf = [impl_->dev newBufferWithLength:sizeof(CascadePlan)
                                                  options:MTLResourceStorageModeShared];
        impl_->caps.simd_width = static_cast<uint32_t>([impl_->pso_cascade_prefix threadExecutionWidth]);
    }
}

MetalRuntime::~MetalRuntime() {
    synchronize();
    impl_->owned_bufs.clear();
}

const MetalDeviceCaps& MetalRuntime::caps() const {
    return impl_->caps;
}

UnifiedBuffer MetalRuntime::alloc_unified(size_t bytes) {
    @autoreleasepool {
        size_t alloc_bytes = std::max<size_t>(bytes, 64);
        id<MTLBuffer> buf = [impl_->dev newBufferWithLength:alloc_bytes
                                                    options:MTLResourceStorageModeShared];
        if (!buf) {
            throw std::runtime_error("cspeed-metal: failed to allocate unified MTLBuffer of " +
                                     std::to_string(alloc_bytes) + " bytes");
        }
        int32_t id = impl_->next_buf_id++;
        impl_->owned_bufs[id] = buf;
        UnifiedBuffer ub;
        ub.ptr = [buf contents];
        ub.bytes = alloc_bytes;
        ub.mtl_buffer = (__bridge void*)buf;
        ub.id = id;
        return ub;
    }
}

void MetalRuntime::free_unified(UnifiedBuffer& buf) {
    if (buf.id > 0) {
        impl_->owned_bufs.erase(buf.id);
    }
    buf = UnifiedBuffer{};
}

void MetalRuntime::synchronize() {
    if (impl_->last_cmd) {
        [impl_->last_cmd waitUntilCompleted];
        impl_->last_cmd = nil;
    }
}

double MetalRuntime::dispatch_kv_scatter(const UnifiedBuffer& k_in_fp16,
                                         const UnifiedBuffer& v_in_fp16,
                                         const UnifiedBuffer& slot_mapping,
                                         const UnifiedBuffer& k_pool,
                                         const UnifiedBuffer& v_pool,
                                         const KvScatterParams& params,
                                         bool wait) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_kv_scatter];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_in_fp16.mtl_buffer    offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_in_fp16.mtl_buffer    offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)slot_mapping.mtl_buffer offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_pool.mtl_buffer       offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_pool.mtl_buffer       offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(params.n_tokens, params.n_kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        impl_->last_cmd = cb;
        if (wait) {
            [cb waitUntilCompleted];
            impl_->last_cmd = nil;
            return cmd_gpu_ms(cb);
        }
        return 0.0;
    }
}

double MetalRuntime::dispatch_cow_copy(const UnifiedBuffer& k_pool,
                                       const UnifiedBuffer& v_pool,
                                       const std::vector<int32_t>& src_blocks,
                                       const std::vector<int32_t>& dst_blocks,
                                       uint32_t n_kv_heads,
                                       uint32_t block_size,
                                       uint32_t row_bytes,
                                       bool wait) {
    if (src_blocks.empty()) return 0.0;
    @autoreleasepool {
        const uint32_t n_ops = static_cast<uint32_t>(src_blocks.size());
        const uint32_t block_bytes = block_size * n_kv_heads * row_bytes;
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_kv_cow];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_pool.mtl_buffer offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_pool.mtl_buffer offset:0 atIndex:1];
        [enc setBytes:src_blocks.data() length:n_ops * sizeof(int32_t) atIndex:2];
        [enc setBytes:dst_blocks.data() length:n_ops * sizeof(int32_t) atIndex:3];
        [enc setBytes:&block_bytes length:sizeof(block_bytes) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_ops, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        impl_->last_cmd = cb;
        if (wait) {
            [cb waitUntilCompleted];
            impl_->last_cmd = nil;
            return cmd_gpu_ms(cb);
        }
        return 0.0;
    }
}

double MetalRuntime::dispatch_cascade_attention(const UnifiedBuffer& q_fp16,
                                                const UnifiedBuffer& k_pool,
                                                const UnifiedBuffer& v_pool,
                                                const UnifiedBuffer& block_tables,
                                                const CascadePlan& plan,
                                                const CascadeAttnParams& params,
                                                const UnifiedBuffer& out_fp16,
                                                bool wait) {
    @autoreleasepool {
        const size_t total_slots = static_cast<size_t>(params.n_splits) + 1;
        const size_t ml_elems = static_cast<size_t>(params.num_seqs) * params.n_heads * total_slots;
        const size_t o_elems = ml_elems * params.head_dim;
        impl_->ensure_cascade_scratch(ml_elems, o_elems);

        // Zero-copy write CascadePlan into unified memory buffer
        std::memcpy([impl_->plan_buf contents], &plan, sizeof(CascadePlan));

        // Encode ALL 3 phases (Prefix Cascade + Unique Tail + LSE Combine) in ONE command buffer!
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Phase 1: Shared-Prefix Cascade Attention (simdgroup_matrix MMA)
        if (plan.total_tiles > 0) {
            [enc setComputePipelineState:impl_->pso_cascade_prefix];
            [enc setBuffer:(__bridge id<MTLBuffer>)q_fp16.mtl_buffer       offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)k_pool.mtl_buffer       offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)v_pool.mtl_buffer       offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)block_tables.mtl_buffer offset:0 atIndex:3];
            [enc setBuffer:impl_->plan_buf                                 offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc setBuffer:impl_->scratch_part_m                           offset:0 atIndex:6];
            [enc setBuffer:impl_->scratch_part_l                           offset:0 atIndex:7];
            [enc setBuffer:impl_->scratch_part_o                           offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(plan.total_tiles),
                                                  params.n_kv_heads, params.n_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // Phase 2: Unique-Tail + Independent Sequences (can run concurrently with Phase 1 — disjoint slots!)
        [enc setComputePipelineState:impl_->pso_cascade_tail];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_fp16.mtl_buffer       offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_pool.mtl_buffer       offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_pool.mtl_buffer       offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)block_tables.mtl_buffer offset:0 atIndex:3];
        [enc setBuffer:impl_->plan_buf                                 offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc setBuffer:impl_->scratch_part_m                           offset:0 atIndex:6];
        [enc setBuffer:impl_->scratch_part_l                           offset:0 atIndex:7];
        [enc setBuffer:impl_->scratch_part_o                           offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(params.num_seqs, params.n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // GPU-side memory barrier (zero host sync!) before Phase 3 LSE Combine
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Phase 3: Fused LSE Combine
        [enc setComputePipelineState:impl_->pso_cascade_combine];
        [enc setBuffer:impl_->scratch_part_m                     offset:0 atIndex:0];
        [enc setBuffer:impl_->scratch_part_l                     offset:0 atIndex:1];
        [enc setBuffer:impl_->scratch_part_o                     offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_fp16.mtl_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(params.num_seqs, params.n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        [cb commit];
        impl_->last_cmd = cb;
        if (wait) {
            [cb waitUntilCompleted];
            impl_->last_cmd = nil;
            return cmd_gpu_ms(cb);
        }
        return 0.0;
    }
}

double MetalRuntime::dispatch_baseline_paged_attention(const UnifiedBuffer& q_fp16,
                                                       const UnifiedBuffer& k_pool,
                                                       const UnifiedBuffer& v_pool,
                                                       const UnifiedBuffer& block_tables,
                                                       const CascadePlan& plan,
                                                       const CascadeAttnParams& params,
                                                       const UnifiedBuffer& out_fp16,
                                                       bool wait) {
    @autoreleasepool {
        const size_t total_slots = static_cast<size_t>(params.n_splits) + 1;
        const size_t ml_elems = static_cast<size_t>(params.num_seqs) * params.n_heads * total_slots;
        const size_t o_elems = ml_elems * params.head_dim;
        impl_->ensure_cascade_scratch(ml_elems, o_elems);

        std::memcpy([impl_->plan_buf contents], &plan, sizeof(CascadePlan));

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:impl_->pso_baseline_paged];
        [enc setBuffer:(__bridge id<MTLBuffer>)q_fp16.mtl_buffer       offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_pool.mtl_buffer       offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_pool.mtl_buffer       offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)block_tables.mtl_buffer offset:0 atIndex:3];
        [enc setBuffer:impl_->plan_buf                                 offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc setBuffer:impl_->scratch_part_m                           offset:0 atIndex:6];
        [enc setBuffer:impl_->scratch_part_l                           offset:0 atIndex:7];
        [enc setBuffer:impl_->scratch_part_o                           offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(params.num_seqs, params.n_heads, params.n_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:impl_->pso_cascade_combine];
        [enc setBuffer:impl_->scratch_part_m                     offset:0 atIndex:0];
        [enc setBuffer:impl_->scratch_part_l                     offset:0 atIndex:1];
        [enc setBuffer:impl_->scratch_part_o                     offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_fp16.mtl_buffer offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(params.num_seqs, params.n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        [cb commit];
        impl_->last_cmd = cb;
        if (wait) {
            [cb waitUntilCompleted];
            impl_->last_cmd = nil;
            return cmd_gpu_ms(cb);
        }
        return 0.0;
    }
}

double MetalRuntime::dispatch_build_expert_tiles(const UnifiedBuffer& expert_counts,
                                                 const UnifiedBuffer& expert_offsets,
                                                 const UnifiedBuffer& tile_descs,
                                                 const UnifiedBuffer& total_tiles_out,
                                                 uint32_t n_experts,
                                                 uint32_t tile_tokens,
                                                 bool wait) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_build_expert_tiles];
        [enc setBuffer:(__bridge id<MTLBuffer>)expert_counts.mtl_buffer   offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)expert_offsets.mtl_buffer  offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)tile_descs.mtl_buffer      offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)total_tiles_out.mtl_buffer offset:0 atIndex:3];
        [enc setBytes:&n_experts length:sizeof(n_experts) atIndex:4];
        [enc setBytes:&tile_tokens length:sizeof(tile_tokens) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        impl_->last_cmd = cb;
        if (wait) {
            [cb waitUntilCompleted];
            impl_->last_cmd = nil;
            return cmd_gpu_ms(cb);
        }
        return 0.0;
    }
}

double MetalRuntime::dispatch_moe_conv_finish(const UnifiedBuffer& expert_rows_fp32,
                                              const UnifiedBuffer& routing_weights_fp32,
                                              const UnifiedBuffer& conv_taps_fp32,
                                              const UnifiedBuffer& conv_ring_fp32,
                                              const UnifiedBuffer& resid_fp32,
                                              const UnifiedBuffer& positions_i32,
                                              const UnifiedBuffer& out_fp32,
                                              const MoeConvFinishParams& params,
                                              bool wait) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_moe_conv_finish];
        [enc setBuffer:(__bridge id<MTLBuffer>)expert_rows_fp32.mtl_buffer     offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)routing_weights_fp32.mtl_buffer offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)conv_taps_fp32.mtl_buffer       offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)conv_ring_fp32.mtl_buffer       offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)resid_fp32.mtl_buffer           offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)positions_i32.mtl_buffer        offset:0 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_fp32.mtl_buffer             offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        const NSUInteger groups = (params.width + 255u) / 256u;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        impl_->last_cmd = cb;
        if (wait) {
            [cb waitUntilCompleted];
            impl_->last_cmd = nil;
            return cmd_gpu_ms(cb);
        }
        return 0.0;
    }
}

KernelBenchResult MetalRuntime::dispatch_m5_gemm(const UnifiedBuffer& A,
                                                 const UnifiedBuffer& B,
                                                 const UnifiedBuffer& scales_B,
                                                 const UnifiedBuffer& C,
                                                 const MppGemmParams& params,
                                                 int warmup,
                                                 int iters) {
    KernelBenchResult res;
    @autoreleasepool {
        auto run_once = [&]() -> double {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (params.quant_bits == 16 && impl_->pso_mpp_gemm_fp16) {
                res.backend = "Apple M5 Metal 4 MPP Neural Accelerator (FP16)";
                [enc setComputePipelineState:impl_->pso_mpp_gemm_fp16];
                [enc setBuffer:(__bridge id<MTLBuffer>)A.mtl_buffer offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)B.mtl_buffer offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)C.mtl_buffer offset:0 atIndex:2];
                [enc setBytes:&params length:sizeof(params) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((params.N + 63u) / 64u, (params.M + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (params.quant_bits == 8 && impl_->pso_mpp_gemm_w8a16) {
                res.backend = "Apple M5 Metal 4 MPP Neural Accelerator (W8A16 Block-Scaled)";
                [enc setComputePipelineState:impl_->pso_mpp_gemm_w8a16];
                [enc setBuffer:(__bridge id<MTLBuffer>)A.mtl_buffer        offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)B.mtl_buffer        offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)scales_B.mtl_buffer offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)C.mtl_buffer        offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((params.N + 31u) / 32u, (params.M + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                res.backend = "Apple M5 simdgroup_matrix (NVFP4-E2M1 W4A16 Block-Scaled)";
                [enc setComputePipelineState:impl_->pso_simd_gemm_w4a16];
                [enc setBuffer:(__bridge id<MTLBuffer>)A.mtl_buffer        offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)B.mtl_buffer        offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)scales_B.mtl_buffer offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)C.mtl_buffer        offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((params.N + 31u) / 32u, (params.M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return cmd_gpu_ms(cb);
        };

        for (int i = 0; i < warmup; ++i) run_once();

        auto t0 = std::chrono::steady_clock::now();
        double sum_gpu_ms = 0.0;
        for (int i = 0; i < iters; ++i) sum_gpu_ms += run_once();
        auto t1 = std::chrono::steady_clock::now();

        res.gpu_ms = sum_gpu_ms / std::max(1, iters);
        res.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, iters);

        const double flops = 2.0 * static_cast<double>(params.M) * params.N * params.K;
        const double sec = (res.gpu_ms > 0.0 ? res.gpu_ms : res.wall_ms) * 1e-3;
        res.achieved_tflops = (flops / sec) * 1e-12;
        const double b_bytes = (params.quant_bits == 16)
                                   ? 2.0 * params.K * params.N
                                   : (params.quant_bits == 8 ? 1.0 * params.K * params.N : 0.5625 * params.K * params.N);
        const double total_bytes = 2.0 * params.M * params.K + b_bytes + 4.0 * params.M * params.N;
        res.achieved_gbps = (total_bytes / sec) * 1e-9;
    }
    return res;
}

}  // namespace cspeed_metal
