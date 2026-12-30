#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "cspeed_metal/inkling2_engine.hpp"
#include "cspeed_metal/paged_kv_manager.hpp"
#include "cspeed_metal/cascade_planner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace cspeed_metal {

namespace {

struct TensorSlice {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct QLinearRef {
    TensorSlice weight;
    TensorSlice scales;
    TensorSlice biases;
};

struct LayerWeights {
    bool sliding = true;
    bool is_boundary = false;
    bool in_loop = false;
    TensorSlice attn_input_query;
    TensorSlice mlp_input_query;
    TensorSlice attn_norm_w;
    TensorSlice mlp_norm_w;
    TensorSlice attn_conv;
    TensorSlice mlp_conv;
    TensorSlice loop_message_query;
    TensorSlice loop_down_t;
    TensorSlice loop_gf_t;
    // Attention
    QLinearRef in_proj;
    QLinearRef q_proj;
    QLinearRef k_proj;
    QLinearRef v_proj;
    QLinearRef o_proj;
    TensorSlice k_conv;
    TensorSlice v_conv;
    TensorSlice k_static;
    TensorSlice v_static;
    TensorSlice q_scale;
    TensorSlice r_scale;
    TensorSlice rel_proj;
    // MoE
    TensorSlice router_weight;
    TensorSlice router_bias;
    QLinearRef w13;
    QLinearRef w2;
    TensorSlice w13_sb;
    TensorSlice w2_sb;
};

// Shader parameter structs (must match shaders/inkling2_native.metal byte-for-byte!)
struct EmbedParams {
    uint32_t T, H, bits, wpr, gpr;
    float eps;
};

struct Layer0PreParams {
    uint32_t T, H;
    float eps;
};

struct AttnResParams {
    uint32_t T, H, num_blocks, num_queries, blocks_stride;
    uint32_t partial_is_f32, partial_already_unit, do_norm, want_f32, want_partial;
    float scale, eps;
};

struct LoopDownParams {
    uint32_t T, H, R, m0, xq_multi, xq_stride;
};

struct LoopUpNormParams {
    uint32_t T, H, R, m0, xq_multi, xq_stride, nw_multi, want_f32;
    float eps;
};

struct QLinearParams {
    uint32_t T, K, N_total, row_start, row_count, out_col_offset, bits, wpr, gpr;
};

struct ShortConvParams {
    uint32_t T, C, in_stride, in_col_offset, has_residual, out_is_f32, res_is_f32, save_hist;
    float scale;
};

struct DynConvParams {
    uint32_t T, C, in_stride, n_kv, out_is_f32, save_hist;
    float scale;
};

struct QkvPostStoreParams {
    uint32_t T, pos_start, in_stride, r_col_offset, kv_capacity, is_sliding, kv_format;
    float qk_clip, r_clip, log_floor, log_alpha;
};

struct RelProjParams {
    uint32_t T, max_dist, rel_extent;
};

struct AttnDecodeParams {
    uint32_t T, pos_start, kv_capacity, is_sliding, kv_format, window, rel_extent;
    uint32_t in_stride, gate_col_offset, sink_col_offset;
    float scale;
};

struct RouterParams {
    uint32_t T, H, E, K;
    float route_scale;
};

struct MoeParams {
    uint32_t T, save_hist;
    float gcap, ucap, conv_scale;
};

struct DfConcatParams { uint32_t T, H, cap_stride; };
struct DfNormParams   { uint32_t T, H, in_is_f32, out_is_f32; float eps; };
struct DfConvParams   { uint32_t L, H, GS, G, KS, set_idx; };
struct DfRopeStoreParams { uint32_t L, n_heads, pos_start, ring_cap, mode; float eps, rope_theta; };
struct DfAttnParams   { uint32_t L, ctx_end, ring_cap, window; float scale; };
struct DfSelectParams { uint32_t P, V, R; int32_t anchor_id; float softcap; uint32_t n_blocks; };

struct DFlashLayerWeights {
    TensorSlice input_ln;
    TensorSlice post_attn_ln;
    TensorSlice attn_conv_base;
    QLinearRef  attn_conv_proj;
    QLinearRef  q_proj, k_proj, v_proj, o_proj;
    TensorSlice q_norm, k_norm;
    TensorSlice mlp_conv_base;
    QLinearRef  mlp_conv_proj;
    QLinearRef  gate_proj, up_proj, down_proj;
};

struct LmHeadParams {
    uint32_t T, K, unpadded_vocab, bits, wpr, gpr;
    float softcap;
    uint32_t only_last_token;
};

struct ArgmaxParams {
    uint32_t T_out, V;
};

struct UnitRmsParams {
    uint32_t T, H;
    float eps;
};

struct BatchedShortConvParams {
    uint32_t B, C, in_stride, in_col_offset, has_residual, out_is_f32, res_is_f32;
    uint32_t slot_stride_f32, state_off_f32;
    float scale;
};

struct BatchedDynConvParams {
    uint32_t B, C, in_stride, n_kv, out_is_f32, slot_stride_f32, state_off_f32;
    float scale;
};

struct BatchedQkvPostParams {
    uint32_t T, is_prefill_single, pos_start, in_stride, r_col_offset, is_sliding, kv_format, max_blocks_per_seq;
    float qk_clip, r_clip, log_floor, log_alpha;
};

struct CascadeGroupDesc {
    int32_t ref_seq;
    int32_t shared_blks;
    int32_t row_start;
    int32_t num_rows;
};

struct BatchedCascadePhase1Params {
    uint32_t num_groups, kv_format, max_blocks_per_seq, rel_extent;
    float scale;
};

struct BatchedAttnDecodeParams {
    uint32_t T, is_prefill_single, pos_start, is_sliding, kv_format, window, rel_extent;
    uint32_t in_stride, gate_col_offset, sink_col_offset, max_blocks_per_seq;
    float scale;
};

struct BatchedMoeSumParams {
    uint32_t B, slot_stride_f32, state_off_f32;
    float conv_scale;
};

struct PagedCowParams {
    uint32_t num_ops, block_u32_words;
};

inline uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((frac & 0x0400u) == 0) { frac <<= 1; --exp; }
            frac &= 0x03FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

} // namespace

struct Inkling2NativeEngine::Impl {
    Inkling2Config cfg;
    uint32_t max_seq = 4096;
    uint32_t max_T = 64;
    uint32_t max_T_logits = 16;
    uint32_t cur_pos = 0;
    std::vector<int32_t> cached_tokens; // exact tokens currently committed in KV + conv states

    // mmap weight backing
    int fd = -1;
    void* mmap_ptr = nullptr;
    size_t mmap_len = 0;

    // Metal core objects
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLBuffer> weightBuf = nil;

    // Compute pipelines
    id<MTLComputePipelineState> pso_embed = nil;
    id<MTLComputePipelineState> pso_layer0_pre = nil;
    id<MTLComputePipelineState> pso_attn_res = nil;
    id<MTLComputePipelineState> pso_loop_down = nil;
    id<MTLComputePipelineState> pso_loop_up_mix = nil;
    id<MTLComputePipelineState> pso_rmsnorm_f2h = nil;
    id<MTLComputePipelineState> pso_qlinear = nil;
    id<MTLComputePipelineState> pso_qlinear_looped = nil;
    id<MTLComputePipelineState> pso_q4_sgmm = nil;
    id<MTLComputePipelineState> pso_lm_head_q4_sgmm = nil;
    id<MTLComputePipelineState> pso_short_conv = nil;
    id<MTLComputePipelineState> pso_dyn_conv = nil;
    id<MTLComputePipelineState> pso_qkv_post = nil;
    id<MTLComputePipelineState> pso_rel_proj = nil;
    id<MTLComputePipelineState> pso_attn_decode = nil;
    id<MTLComputePipelineState> pso_router_gemv = nil;
    id<MTLComputePipelineState> pso_router_select = nil;
    id<MTLComputePipelineState> pso_moe_w13_t1 = nil;
    id<MTLComputePipelineState> pso_moe_w2_conv_t1 = nil;
    id<MTLComputePipelineState> pso_moe_build_segs = nil;
    id<MTLComputePipelineState> pso_moe_w13_grp = nil;
    id<MTLComputePipelineState> pso_moe_w2_grp = nil;
    id<MTLComputePipelineState> pso_moe_sum_conv = nil;
    id<MTLComputePipelineState> pso_lm_head = nil;
    id<MTLComputePipelineState> pso_lm_head_batched = nil;
    id<MTLComputePipelineState> pso_argmax1 = nil;
    id<MTLComputePipelineState> pso_argmax2 = nil;
    id<MTLComputePipelineState> pso_unit_rms = nil;
    id<MTLComputePipelineState> pso_copy_half = nil;
    id<MTLComputePipelineState> pso_copy_f32 = nil;
    // DFlash2 native compute pipelines
    id<MTLComputePipelineState> pso_df_concat = nil;
    id<MTLComputePipelineState> pso_df_rmsnorm = nil;
    id<MTLComputePipelineState> pso_df_h2f = nil;
    id<MTLComputePipelineState> pso_df_dyn_conv = nil;
    id<MTLComputePipelineState> pso_df_rope_store = nil;
    id<MTLComputePipelineState> pso_df_block_attn = nil;
    id<MTLComputePipelineState> pso_df_silu_mul = nil;
    id<MTLComputePipelineState> pso_df_topk1 = nil;
    id<MTLComputePipelineState> pso_df_topk2_sel = nil;
    id<MTLComputePipelineState> pso_lm_head_q4_topk16 = nil;
    id<MTLComputePipelineState> pso_step_commit = nil;
    id<MTLComputePipelineState> pso_q4_mpp_prefill = nil;
    id<MTLComputePipelineState> pso_q4_mpp_looped = nil;
    // Continuous Batching + Paged-KV + Multi-Family Cascade pipelines
    id<MTLComputePipelineState> pso_short_conv_b = nil;
    id<MTLComputePipelineState> pso_dyn_conv_b = nil;
    id<MTLComputePipelineState> pso_qkv_post_b = nil;
    id<MTLComputePipelineState> pso_attn_cascade_p1 = nil;
    id<MTLComputePipelineState> pso_attn_decode_b = nil;
    id<MTLComputePipelineState> pso_moe_sum_conv_b = nil;
    id<MTLComputePipelineState> pso_paged_cow_copy = nil;

    // DFlash2 state & mmap weights
    bool df_loaded = false;
    int df_fd = -1;
    void* df_mmap_ptr = nullptr;
    size_t df_mmap_len = 0;
    id<MTLBuffer> dfWeightBuf = nil;
    uint32_t df_num_layers = 5;
    uint32_t df_inter = 6912;
    uint32_t df_n_heads = 32;
    uint32_t df_n_kv = 8;
    uint32_t df_head_dim = 128;
    uint32_t df_window = 2048;
    uint32_t df_bits = 4;
    uint32_t df_gs = 64;
    uint32_t df_conv_gs = 16;
    uint32_t df_conv_ks = 2;
    uint32_t df_mask_id = 200056;
    uint32_t df_sel_rank = 256;
    float df_eps = 1e-6f;
    float df_rope_theta = 10000.0f;
    float df_softcap = 30.0f;
    uint32_t df_ctx_pos = 0;
    QLinearRef df_fc;
    TensorSlice df_hidden_norm;
    TensorSlice df_norm;
    QLinearRef df_sel_hidden_proj;
    TensorSlice df_sel_pred_cb;
    TensorSlice df_sel_succ_cb;
    std::vector<DFlashLayerWeights> df_layers;
    std::vector<id<MTLBuffer>> df_ring_k;
    std::vector<id<MTLBuffer>> df_ring_v;
    // DFlash2 scratch buffers
    id<MTLBuffer> dfCatBuf = nil;
    id<MTLBuffer> dfCtxBuf = nil;
    id<MTLBuffer> dfCtxNormBuf = nil;
    id<MTLBuffer> dfTokBuf = nil;
    id<MTLBuffer> dfHEmbBuf = nil;
    id<MTLBuffer> dfHF32Buf = nil;
    id<MTLBuffer> dfXNormBuf = nil;
    id<MTLBuffer> dfDynBuf = nil;
    id<MTLBuffer> dfXConvBuf = nil;
    id<MTLBuffer> dfQBuf = nil;
    id<MTLBuffer> dfQRotBuf = nil;
    id<MTLBuffer> dfCtxKBuf = nil;
    id<MTLBuffer> dfCtxVBuf = nil;
    id<MTLBuffer> dfPropKBuf = nil;
    id<MTLBuffer> dfPropKRotBuf = nil;
    id<MTLBuffer> dfPropVBuf = nil;
    id<MTLBuffer> dfAttnOutBuf = nil;
    id<MTLBuffer> dfOProjBuf = nil;
    id<MTLBuffer> dfGateBuf = nil;
    id<MTLBuffer> dfUpBuf = nil;
    id<MTLBuffer> dfActBuf = nil;
    id<MTLBuffer> dfDownBuf = nil;
    id<MTLBuffer> dfDraftHidBuf = nil;
    id<MTLBuffer> dfSelProjBuf = nil;
    id<MTLBuffer> dfBlkValsBuf = nil;
    id<MTLBuffer> dfBlkIdsBuf = nil;
    id<MTLBuffer> dfDraftOutBuf = nil;

    // Parsed weight offsets
    std::unordered_map<std::string, TensorSlice> slices;
    QLinearRef embed_ref;
    TensorSlice embed_norm_w;
    TensorSlice final_input_query;
    TensorSlice final_norm_w;
    QLinearRef lm_head_ref;
    std::vector<LayerWeights> layers;

    // Static Unified Memory scratch arena
    id<MTLBuffer> tokenIdsBuf = nil;
    id<MTLBuffer> hBuf = nil;
    id<MTLBuffer> hNextBuf = nil;
    id<MTLBuffer> preludeHBuf = nil;
    id<MTLBuffer> blocksBuf = nil;
    id<MTLBuffer> bankBuf = nil;
    id<MTLBuffer> messagesBuf = nil;
    id<MTLBuffer> mixedBuf = nil;
    id<MTLBuffer> loopLowBuf = nil;
    id<MTLBuffer> loopOvBuf = nil;
    id<MTLBuffer> normOutHalfBuf = nil;
    id<MTLBuffer> normOutF32Buf = nil;
    id<MTLBuffer> qkvProjBuf = nil;
    id<MTLBuffer> kProjBuf = nil;
    id<MTLBuffer> vProjBuf = nil;
    id<MTLBuffer> kConvOutBuf = nil;
    id<MTLBuffer> vConvOutBuf = nil;
    id<MTLBuffer> qBuf = nil;
    id<MTLBuffer> rBuf = nil;
    id<MTLBuffer> relBuf = nil;
    id<MTLBuffer> attnGatedBuf = nil;
    id<MTLBuffer> oProjOutBuf = nil;
    id<MTLBuffer> residualBuf = nil;
    id<MTLBuffer> routerLogitsBuf = nil;
    id<MTLBuffer> routerIndsBuf = nil;
    id<MTLBuffer> routerWeightsBuf = nil;
    id<MTLBuffer> moeActBuf = nil;
    id<MTLBuffer> moeZBuf = nil;
    id<MTLBuffer> segExpIdsBuf = nil;
    id<MTLBuffer> segStartsBuf = nil;
    id<MTLBuffer> segEndsBuf = nil;
    id<MTLBuffer> segTokIdsBuf = nil;
    id<MTLBuffer> segPairOutBuf = nil;
    id<MTLBuffer> segMetaBuf = nil;
    id<MTLBuffer> finalHiddenBuf = nil;
    id<MTLBuffer> logitsBuf = nil;
    id<MTLBuffer> argmaxPartValBuf = nil;
    id<MTLBuffer> argmaxPartIdxBuf = nil;
    id<MTLBuffer> argmaxOutBuf = nil;
    id<MTLBuffer> gpuTokenRingBuf = nil;
    id<MTLBuffer> captureBuf = nil;

    // Per-visit KV caches & conv states (48 visits)
    uint32_t full_kv_format = 0; // 0 = FP16 (256B), 1 = INT8 (132B), 2 = NVFP4-E2M1 (80B)
    size_t total_kv_bytes = 0;
    struct VisitState {
        bool sliding = true;
        uint32_t kv_cap = 1024;
        uint32_t kv_format = 0; // sliding stays FP16; full uses full_kv_format!
        id<MTLBuffer> k_cache = nil;
        id<MTLBuffer> v_cache = nil;
        // 4 conv states in one contiguous buffer per visit:
        // [0] k_conv: 3 * 1024 fp32
        // [1] v_conv: 3 * 1024 fp32
        // [2] attn_conv: 3 * 2304 fp32
        // [3] mlp_conv: 3 * 2304 fp32
        id<MTLBuffer> conv_buf = nil;
        size_t off_k = 0;
        size_t off_v = 0;
        size_t off_attn = 0;
        size_t off_mlp = 0;
        size_t total_conv_bytes = 0;
        // Exact verify history buffer (for partial rollback: 3 + max_T_logits = 19 rows per conv!)
        id<MTLBuffer> hist_buf = nil;
        size_t hoff_k = 0;
        size_t hoff_v = 0;
        size_t hoff_attn = 0;
        size_t hoff_mlp = 0;
    };
    std::vector<VisitState> visits;
    std::vector<std::vector<uint8_t>> conv_snapshots;
    uint32_t boundary_snap_pos = 0;
    std::vector<std::vector<uint8_t>> boundary_conv_snaps;

    // Continuous Batching + Modular MAX PagedKVCacheManager + Multi-Family CascadePlanner Arena
    struct BatchVisitState {
        bool sliding = true;
        uint32_t kv_format = 0;
        size_t head_bytes = 256;
        id<MTLBuffer> k_pool = nil;
        id<MTLBuffer> v_pool = nil;
        id<MTLBuffer> conv_pool = nil;
        uint32_t slot_stride_f32 = 0;
    };
    bool batch_ready = false;
    uint32_t batch_max_slots = 0;
    uint32_t batch_num_blocks = 0;
    int32_t batch_next_seq_id = 1;
    std::unique_ptr<PagedKVCacheManager> kv_mgr;
    std::unique_ptr<CascadePlanner> cascade_planner;
    std::vector<BatchVisitState> batch_visits;
    id<MTLBuffer> bSeqPosBuf = nil;
    id<MTLBuffer> bSeqSlotsBuf = nil;
    id<MTLBuffer> bBlockTablesBuf = nil;
    id<MTLBuffer> bSeqSharedKeysBuf = nil;
    id<MTLBuffer> bCascadeGroupsBuf = nil;
    id<MTLBuffer> bCascadeSeqsBuf = nil;
    id<MTLBuffer> bPartMBuf = nil;
    id<MTLBuffer> bPartLBuf = nil;
    id<MTLBuffer> bPartOBuf = nil;
    id<MTLBuffer> bCowSrcBuf = nil;
    id<MTLBuffer> bCowDstBuf = nil;

    ~Impl() {
        dfWeightBuf = nil;
        if (df_mmap_ptr && df_mmap_ptr != MAP_FAILED) munmap(df_mmap_ptr, df_mmap_len);
        if (df_fd >= 0) close(df_fd);
        weightBuf = nil;
        if (mmap_ptr && mmap_ptr != MAP_FAILED) {
            munmap(mmap_ptr, mmap_len);
        }
        if (fd >= 0) close(fd);
    }

    TensorSlice req(const std::string& name) const {
        auto it = slices.find(name);
        if (it == slices.end()) {
            throw std::runtime_error("Missing tensor in .cspeed pack: " + name);
        }
        return it->second;
    }

    QLinearRef req_qlinear(const std::string& prefix) const {
        return QLinearRef{
            req(prefix + ".weight"),
            req(prefix + ".scales"),
            req(prefix + ".biases"),
        };
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t sz = (bytes == 0) ? 256 : ((bytes + 255) & ~size_t(255));
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(sz) + " bytes)");
        std::memset(b.contents, 0, sz);
        return b;
    }

    id<MTLComputePipelineState> make_pso(NSString* fn_name) {
        id<MTLFunction> fn = [library newFunctionWithName:fn_name];
        if (!fn) {
            throw std::runtime_error(std::string("Missing Metal kernel function: ") + [fn_name UTF8String]);
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error(std::string("Pipeline compile error for ") + [fn_name UTF8String] + ": " + msg);
        }
        return pso;
    }

    void load_pack(const std::string& pack_path) {
        fd = open(pack_path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open .cspeed pack: " + pack_path);
        struct stat st {};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed on: " + pack_path);
        mmap_len = static_cast<size_t>(st.st_size);

        // Read header prefix (24 bytes: magic[8], version[4], json_len[4], total_size[8])
        uint8_t hdr[24];
        if (pread(fd, hdr, 24, 0) != 24) throw std::runtime_error("Failed to read .cspeed header");
        if (std::memcmp(hdr, "CSPDM5V1", 8) != 0) throw std::runtime_error("Invalid .cspeed magic");
        uint32_t version = 0, json_len = 0;
        uint64_t declared_size = 0;
        std::memcpy(&version, hdr + 8, 4);
        std::memcpy(&json_len, hdr + 12, 4);
        std::memcpy(&declared_size, hdr + 16, 8);
        if (version != 1) throw std::runtime_error("Unsupported .cspeed version");
        if (declared_size != mmap_len) throw std::runtime_error("File size mismatch in .cspeed pack");

        std::string json_str(json_len, '\0');
        if (pread(fd, json_str.data(), json_len, 24) != static_cast<ssize_t>(json_len)) {
            throw std::runtime_error("Failed to read .cspeed JSON manifest");
        }

        NSData* data = [NSData dataWithBytes:json_str.data() length:json_str.size()];
        NSError* err = nil;
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (!root || err) {
            throw std::runtime_error("Failed to parse .cspeed JSON manifest");
        }

        NSDictionary* c = root[@"config"];
        cfg.hidden_size = [c[@"hidden_size"] unsignedIntValue];
        cfg.num_hidden_layers = [c[@"num_hidden_layers"] unsignedIntValue];
        cfg.vocab_size = [c[@"vocab_size"] unsignedIntValue];
        cfg.unpadded_vocab_size = [c[@"unpadded_vocab_size"] unsignedIntValue];
        cfg.eos_token_id = [c[@"eos_token_id"] unsignedIntValue];
        cfg.num_attention_heads = [c[@"num_attention_heads"] unsignedIntValue];
        cfg.num_key_value_heads = [c[@"num_key_value_heads"] unsignedIntValue];
        cfg.head_dim = [c[@"head_dim"] unsignedIntValue];
        cfg.sliding_window_size = [c[@"sliding_window_size"] unsignedIntValue];
        cfg.d_rel = [c[@"d_rel"] unsignedIntValue];
        cfg.rel_extent = [c[@"rel_extent"] unsignedIntValue];
        cfg.sconv_kernel_size = [c[@"sconv_kernel_size"] unsignedIntValue];
        cfg.rms_norm_eps = [c[@"rms_norm_eps"] floatValue];
        cfg.qk_l2_clip_threshold = [c[@"qk_l2_clip_threshold"] floatValue];
        cfg.rel_l2_clip_threshold = [c[@"rel_l2_clip_threshold"] floatValue];
        cfg.log_scaling_n_floor = [c[@"log_scaling_n_floor"] floatValue];
        cfg.log_scaling_alpha = [c[@"log_scaling_alpha"] floatValue];
        cfg.n_routed_experts = [c[@"n_routed_experts"] unsignedIntValue];
        cfg.num_experts_per_tok = [c[@"num_experts_per_tok"] unsignedIntValue];
        cfg.intermediate_size = [c[@"intermediate_size"] unsignedIntValue];
        cfg.mlp_gate_softcap = [c[@"mlp_gate_softcap"] floatValue];
        cfg.mlp_up_softcap = [c[@"mlp_up_softcap"] floatValue];
        cfg.route_scale = [c[@"route_scale"] floatValue];
        cfg.final_logit_softcapping = [c[@"final_logit_softcapping"] floatValue];
        cfg.n_layers_per_attn_res_block = [c[@"n_layers_per_attn_res_block"] unsignedIntValue];
        cfg.loop_start = [c[@"loop_start"] unsignedIntValue];
        cfg.loop_end = [c[@"loop_end"] unsignedIntValue];
        cfg.num_passes = [c[@"num_passes"] unsignedIntValue];
        cfg.gate_rank = [c[@"gate_rank"] unsignedIntValue];
        cfg.attn_bits = [c[@"attn_bits"] unsignedIntValue];
        cfg.head_bits = [c[@"head_bits"] unsignedIntValue];
        cfg.embed_bits = [c[@"embed_bits"] unsignedIntValue];
        cfg.expert_bits = [c[@"expert_bits"] unsignedIntValue];
        cfg.group_size = [c[@"group_size"] unsignedIntValue];
        cfg.layout_version = c[@"layout_version"] ? [c[@"layout_version"] unsignedIntValue] : 1u;

        cfg.sliding_mask.clear();
        for (NSNumber* v in c[@"sliding_mask"]) {
            cfg.sliding_mask.push_back(static_cast<uint8_t>([v unsignedIntValue]));
        }
        cfg.schedule.clear();
        for (NSArray* pair in c[@"schedule"]) {
            cfg.schedule.emplace_back([pair[0] unsignedIntValue], [pair[1] unsignedIntValue]);
        }

        NSDictionary* tensors = root[@"tensors"];
        for (NSString* key in tensors) {
            NSDictionary* info = tensors[key];
            slices[[key UTF8String]] = TensorSlice{
                [info[@"offset"] unsignedLongLongValue],
                [info[@"nbytes"] unsignedLongLongValue],
            };
        }

        // Resolve all tensor offsets once
        embed_ref = req_qlinear("embed");
        embed_norm_w = req("embed_norm.weight");
        final_input_query = req("final_input.query");
        final_norm_w = req("norm.weight");
        lm_head_ref = req_qlinear("lm_head");

        layers.resize(cfg.num_hidden_layers);
        for (uint32_t li = 0; li < cfg.num_hidden_layers; ++li) {
            LayerWeights& lw = layers[li];
            std::string p = "L" + std::to_string(li);
            lw.sliding = (cfg.sliding_mask[li] != 0);
            lw.is_boundary = (li % cfg.n_layers_per_attn_res_block == 0);
            lw.in_loop = (li >= cfg.loop_start && li < cfg.loop_end);
            if (li > 0) lw.attn_input_query = req(p + ".attn_input.query");
            lw.mlp_input_query = req(p + ".mlp_input.query");
            lw.attn_norm_w = req(p + ".attn_norm.weight");
            lw.mlp_norm_w = req(p + ".mlp_norm.weight");
            lw.attn_conv = req(p + ".attn_conv");
            lw.mlp_conv = req(p + ".mlp_conv");
            if (lw.in_loop) {
                lw.loop_message_query = req(p + ".loop_message.query");
                lw.loop_down_t = req(p + ".loop_down_t");
                lw.loop_gf_t = req(p + ".loop_gf_t");
            }
            if (lw.sliding) {
                lw.in_proj = req_qlinear(p + ".attn.in_proj");
                lw.k_conv = req(p + ".attn.k_conv");
                lw.v_conv = req(p + ".attn.v_conv");
            } else {
                lw.q_proj = req_qlinear(p + ".attn.q_proj");
                lw.k_proj = req_qlinear(p + ".attn.k_proj");
                lw.v_proj = req_qlinear(p + ".attn.v_proj");
                lw.k_static = req(p + ".attn.k_static");
                lw.v_static = req(p + ".attn.v_static");
            }
            lw.o_proj = req_qlinear(p + ".attn.o_proj");
            lw.q_scale = req(p + ".attn.q_scale");
            lw.r_scale = req(p + ".attn.r_scale");
            lw.rel_proj = req(p + ".attn.rel_proj");

            lw.router_weight = req(p + ".mlp.router_weight");
            lw.router_bias = req(p + ".mlp.router_bias");
            if (cfg.layout_version >= 2u) {
                lw.w13_sb = req(p + ".mlp.w13.superblock");
                lw.w2_sb  = req(p + ".mlp.w2.superblock");
            } else {
                lw.w13 = req_qlinear(p + ".mlp.w13");
                lw.w2 = req_qlinear(p + ".mlp.w2");
            }
        }

        // Zero-copy mmap into Unified Memory MTLBuffer (<100 ms cold load!)
        mmap_ptr = mmap(nullptr, mmap_len, PROT_READ, MAP_SHARED, fd, 0);
        if (mmap_ptr == MAP_FAILED) {
            throw std::runtime_error("mmap() failed on .cspeed pack");
        }
        madvise(mmap_ptr, mmap_len, MADV_WILLNEED);
        weightBuf = [device newBufferWithBytesNoCopy:mmap_ptr
                                              length:mmap_len
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
        if (!weightBuf) {
            throw std::runtime_error("newBufferWithBytesNoCopy failed (check 16 KiB alignment & maxBufferLength)");
        }
    }

    void compile_shaders(const std::string& shader_path) {
        std::ifstream ifs(shader_path);
        if (!ifs) throw std::runtime_error("Failed to open shader file: " + shader_path);
        std::stringstream ss;
        ss << ifs.rdbuf();
        std::string src = ss.str();

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        // Use Metal 3.2/4.0 with safe IEEE math (exact -INFINITY & precise::tanh/rsqrt)
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
            opts.mathMode = MTLMathModeSafe;
        } else {
            opts.languageVersion = MTLLanguageVersion3_2;
        }
        NSError* err = nil;
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                       options:opts
                                         error:&err];
        if (!library) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
            throw std::runtime_error("Metal shader compile failed: " + msg);
        }

        pso_embed           = make_pso(@"inkling2_embed_rmsnorm");
        pso_layer0_pre      = make_pso(@"inkling2_layer0_pre");
        pso_attn_res        = make_pso(@"inkling2_attn_res_fused");
        pso_loop_down       = make_pso(@"inkling2_loop_down_bf16");
        pso_loop_up_mix     = make_pso(@"inkling2_loop_up_mix_bf16");
        pso_rmsnorm_f2h     = make_pso(@"inkling2_rmsnorm_f32_to_half");
        pso_qlinear         = make_pso(@"inkling2_qlinear");
        pso_qlinear_looped  = make_pso(@"inkling2_qlinear_looped_inproj");
        pso_q4_sgmm         = make_pso(@"inkling2_q4_sgmm");
        pso_lm_head_q4_sgmm = make_pso(@"inkling2_lm_head_q4_sgmm");
        pso_short_conv      = make_pso(@"inkling2_short_conv");
        pso_dyn_conv        = make_pso(@"inkling2_dynamic_conv");
        pso_qkv_post        = make_pso(@"inkling2_qkv_post_store");
        pso_rel_proj        = make_pso(@"inkling2_rel_proj");
        pso_attn_decode     = make_pso(@"inkling2_attn_decode_gated");
        pso_router_gemv     = make_pso(@"inkling2_router_gemv");
        pso_router_select   = make_pso(@"inkling2_router_select");
        if (cfg.layout_version >= 2u && cfg.expert_bits == 3u) {
            pso_moe_w13_t1      = make_pso(@"inkling2_moe_sb3_w13_t1");
            pso_moe_w2_conv_t1  = make_pso(@"inkling2_moe_sb3_w2_conv_resid_t1");
            pso_moe_w13_grp     = make_pso(@"inkling2_moe_sb3_w13_grouped");
            pso_moe_w2_grp      = make_pso(@"inkling2_moe_sb3_w2_grouped");
        } else if (cfg.expert_bits == 2u) {
            pso_moe_w13_t1      = make_pso(@"inkling2_moe_2bit_w13_t1");
            pso_moe_w2_conv_t1  = make_pso(@"inkling2_moe_2bit_w2_conv_resid_t1");
            pso_moe_w13_grp     = make_pso(@"inkling2_moe_2bit_w13_grouped");
            pso_moe_w2_grp      = make_pso(@"inkling2_moe_2bit_w2_grouped");
        } else {
            pso_moe_w13_t1      = make_pso(@"inkling2_moe_3bit_w13_t1");
            pso_moe_w2_conv_t1  = make_pso(@"inkling2_moe_3bit_w2_conv_resid_t1");
            pso_moe_w13_grp     = make_pso(@"inkling2_moe_3bit_w13_grouped");
            pso_moe_w2_grp      = make_pso(@"inkling2_moe_3bit_w2_grouped");
        }
        pso_moe_build_segs  = make_pso(@"inkling2_moe_build_segments");
        pso_moe_sum_conv    = make_pso(@"inkling2_moe_sum_conv_resid");
        pso_lm_head         = make_pso(@"inkling2_lm_head_softcap");
        pso_lm_head_batched = make_pso(@"inkling2_lm_head_softcap_batched");
        pso_argmax1         = make_pso(@"inkling2_argmax_stage1");
        pso_argmax2         = make_pso(@"inkling2_argmax_stage2");
        pso_unit_rms        = make_pso(@"inkling2_unit_rms_half_to_f32");
        pso_copy_half       = make_pso(@"inkling2_copy_half");
        pso_copy_f32        = make_pso(@"inkling2_copy_f32");
        pso_df_concat       = make_pso(@"dflash2_concat_features");
        pso_df_rmsnorm      = make_pso(@"dflash2_rmsnorm");
        pso_df_h2f          = make_pso(@"dflash2_half_to_f32");
        pso_df_dyn_conv     = make_pso(@"dflash2_dyn_conv");
        pso_df_rope_store   = make_pso(@"dflash2_qk_norm_rope_store");
        pso_df_block_attn   = make_pso(@"dflash2_block_attn");
        pso_df_silu_mul     = make_pso(@"dflash2_silu_mul");
        pso_df_topk1        = make_pso(@"dflash2_topk16_stage1");
        pso_df_topk2_sel    = make_pso(@"dflash2_topk16_stage2_select");
        pso_lm_head_q4_topk16 = make_pso(@"inkling2_lm_head_q4_sgmm_topk16");
        pso_step_commit     = make_pso(@"inkling2_step_commit_token");
        if (@available(macOS 26.0, *)) {
            if ([library newFunctionWithName:@"inkling2_q4_mpp_prefill"] != nil) {
                pso_q4_mpp_prefill = make_pso(@"inkling2_q4_mpp_prefill");
                pso_q4_mpp_looped  = make_pso(@"inkling2_q4_mpp_looped_inproj");
            }
        }
        pso_short_conv_b    = make_pso(@"inkling2_short_conv_batched");
        pso_dyn_conv_b      = make_pso(@"inkling2_dynamic_conv_batched");
        pso_qkv_post_b      = make_pso(@"inkling2_qkv_post_store_batched");
        pso_attn_cascade_p1 = make_pso(@"inkling2_attn_cascade_prefix_phase1");
        pso_attn_decode_b   = make_pso(@"inkling2_attn_decode_paged_batched");
        pso_moe_sum_conv_b  = make_pso(@"inkling2_moe_sum_conv_resid_batched");
        pso_paged_cow_copy  = make_pso(@"inkling2_paged_cow_copy");
    }

    void alloc_arena() {
        const size_t H = cfg.hidden_size; // 2304
        const size_t T = max_T;

        tokenIdsBuf      = alloc_shared(T * sizeof(int32_t));
        hBuf             = alloc_shared(T * H * 2);
        hNextBuf         = alloc_shared(T * H * 2);
        preludeHBuf      = alloc_shared(T * H * 2);
        blocksBuf        = alloc_shared(4 * T * H * 4);
        bankBuf          = alloc_shared(2 * T * H * 4);
        messagesBuf      = alloc_shared(T * 4 * H * 4);
        mixedBuf         = alloc_shared(T * 3 * H * 4);
        loopLowBuf       = alloc_shared(3 * T * cfg.gate_rank * 4);
        loopOvBuf        = alloc_shared(3 * T * H * 4);
        normOutHalfBuf   = alloc_shared(3 * T * H * 2);
        normOutF32Buf    = alloc_shared(T * H * 4);
        qkvProjBuf       = alloc_shared(T * 8600 * 2);
        kProjBuf         = alloc_shared(T * 1056 * 2);
        vProjBuf         = alloc_shared(T * 1056 * 2);
        kConvOutBuf      = alloc_shared(T * 1024 * 2);
        vConvOutBuf      = alloc_shared(T * 1024 * 4);
        qBuf             = alloc_shared(T * 24 * 128 * 2);
        rBuf             = alloc_shared(T * 24 * 16 * 2);
        relBuf           = alloc_shared(T * 24 * cfg.rel_extent * 2);
        attnGatedBuf     = alloc_shared(T * 3072 * 2);
        oProjOutBuf      = alloc_shared(T * H * 2);
        residualBuf      = alloc_shared(T * H * 4);
        routerLogitsBuf  = alloc_shared(T * cfg.n_routed_experts * sizeof(float));
        routerIndsBuf    = alloc_shared(T * 8 * sizeof(uint32_t));
        routerWeightsBuf = alloc_shared(T * 8 * sizeof(float));
        moeActBuf        = alloc_shared(T * 8 * cfg.intermediate_size * 2);
        moeZBuf          = alloc_shared(T * 8 * H * 2);
        segExpIdsBuf     = alloc_shared(T * 8 * sizeof(uint32_t));
        segStartsBuf     = alloc_shared(T * 8 * sizeof(uint32_t));
        segEndsBuf       = alloc_shared(T * 8 * sizeof(uint32_t));
        segTokIdsBuf     = alloc_shared(T * 8 * sizeof(uint32_t));
        segPairOutBuf    = alloc_shared(T * 8 * sizeof(uint32_t));
        segMetaBuf       = alloc_shared(16);
        finalHiddenBuf   = alloc_shared(T * H * 2);
        logitsBuf        = alloc_shared(max_T_logits * cfg.unpadded_vocab_size * sizeof(float));
        argmaxPartValBuf = alloc_shared(max_T_logits * 256 * sizeof(float));
        argmaxPartIdxBuf = alloc_shared(max_T_logits * 256 * sizeof(uint32_t));
        argmaxOutBuf     = alloc_shared(max_T_logits * sizeof(int32_t));
        gpuTokenRingBuf  = alloc_shared(64 * sizeof(int32_t));
        captureBuf       = alloc_shared(4 * T * H * 2);

        // Allocate per-visit KV caches and conv states (48 visits)
        visits.resize(cfg.schedule.size());
        conv_snapshots.resize(cfg.schedule.size());
        total_kv_bytes = 0;
        for (size_t v = 0; v < cfg.schedule.size(); ++v) {
            uint32_t li = cfg.schedule[v].first;
            VisitState& vs = visits[v];
            vs.sliding = (cfg.sliding_mask[li] != 0);
            vs.kv_cap = vs.sliding ? cfg.sliding_window_size : max_seq;
            vs.kv_format = vs.sliding ? 0u : full_kv_format;
            size_t head_bytes = (vs.kv_format == 0u) ? 256u : ((vs.kv_format == 1u) ? 132u : 80u);
            size_t kv_bytes = size_t(vs.kv_cap) * cfg.num_key_value_heads * head_bytes;
            vs.k_cache = alloc_shared(kv_bytes);
            vs.v_cache = alloc_shared(kv_bytes);
            total_kv_bytes += kv_bytes * 2;

            // 4 conv states packed at 256-byte offsets
            size_t k_sz = ((3 * 1024 * 4) + 255) & ~size_t(255);
            size_t a_sz = ((3 * H * 4) + 255) & ~size_t(255);
            vs.off_k = 0;
            vs.off_v = k_sz;
            vs.off_attn = k_sz * 2;
            vs.off_mlp = k_sz * 2 + a_sz;
            vs.total_conv_bytes = k_sz * 2 + a_sz * 2;
            vs.conv_buf = alloc_shared(vs.total_conv_bytes);

            // Verify rollback history buffer: (3 + max_T_logits) rows per conv
            const size_t hrows = 3 + max_T_logits;
            size_t hk_sz = ((hrows * 1024 * 4) + 255) & ~size_t(255);
            size_t ha_sz = ((hrows * H * 4) + 255) & ~size_t(255);
            vs.hoff_k = 0;
            vs.hoff_v = hk_sz;
            vs.hoff_attn = hk_sz * 2;
            vs.hoff_mlp = hk_sz * 2 + ha_sz;
            vs.hist_buf = alloc_shared(hk_sz * 2 + ha_sz * 2);
        }
    }

    // Helper: dispatch QLinear (4-bit or 8-bit) with explicit weight buffer
    void encode_qlinear_buf(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> wBuf,
        id<MTLBuffer> xBuf, size_t xOff,
        const QLinearRef& ref,
        id<MTLBuffer> outBuf, size_t outOff,
        uint32_t T, uint32_t K, uint32_t N_total,
        uint32_t row_start, uint32_t row_count, uint32_t out_col_offset,
        uint32_t bits, uint32_t gs
    ) {
        QLinearParams p;
        p.T = T; p.K = K; p.N_total = N_total;
        p.row_start = row_start; p.row_count = row_count; p.out_col_offset = out_col_offset;
        p.bits = bits; p.wpr = (K * bits) / 32u; p.gpr = K / gs;

        if (T >= 16 && bits == 4u && gs == 64u && pso_q4_mpp_prefill != nil) {
            // Apple M5 Metal 4 Hardware Neural Accelerator (`mpp::tensor_ops::matmul2d`, 64x64x64 tiles)!
            [enc setComputePipelineState:pso_q4_mpp_prefill];
            [enc setBuffer:xBuf offset:xOff atIndex:0];
            [enc setBuffer:wBuf offset:ref.weight.offset atIndex:1];
            [enc setBuffer:wBuf offset:ref.scales.offset atIndex:2];
            [enc setBuffer:wBuf offset:ref.biases.offset atIndex:3];
            [enc setBuffer:outBuf offset:outOff atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(row_count, 64u), ceil_div(T, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (T >= 2 && bits == 4u && gs == 64u) {
            // Apple M5 Hardware simdgroup_matrix 8x8 MMA: 1 weight pass for up to 8 tokens, 0 spills!
            [enc setComputePipelineState:pso_q4_sgmm];
            [enc setBuffer:xBuf offset:xOff atIndex:0];
            [enc setBuffer:wBuf offset:ref.weight.offset atIndex:1];
            [enc setBuffer:wBuf offset:ref.scales.offset atIndex:2];
            [enc setBuffer:wBuf offset:ref.biases.offset atIndex:3];
            [enc setBuffer:outBuf offset:outOff atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(row_count, 32u), ceil_div(T, 8u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_qlinear];
            [enc setBuffer:xBuf offset:xOff atIndex:0];
            [enc setBuffer:wBuf offset:ref.weight.offset atIndex:1];
            [enc setBuffer:wBuf offset:ref.scales.offset atIndex:2];
            [enc setBuffer:wBuf offset:ref.biases.offset atIndex:3];
            [enc setBuffer:outBuf offset:outOff atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(row_count, 16u), ceil_div(T, 8u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_qlinear(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> xBuf, size_t xOff,
        const QLinearRef& ref,
        id<MTLBuffer> outBuf, size_t outOff,
        uint32_t T, uint32_t K, uint32_t N_total,
        uint32_t row_start, uint32_t row_count, uint32_t out_col_offset,
        uint32_t bits
    ) {
        encode_qlinear_buf(enc, weightBuf, xBuf, xOff, ref, outBuf, outOff,
                           T, K, N_total, row_start, row_count, out_col_offset, bits, cfg.group_size);
    }

    void encode_copy_half(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, size_t sOff,
                          id<MTLBuffer> dst, size_t dOff, uint32_t N) {
        [enc setComputePipelineState:pso_copy_half];
        [enc setBuffer:src offset:sOff atIndex:0];
        [enc setBuffer:dst offset:dOff atIndex:1];
        [enc setBytes:&N length:sizeof(N) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 256u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_copy_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, size_t sOff,
                         id<MTLBuffer> dst, size_t dOff, uint32_t N) {
        [enc setComputePipelineState:pso_copy_f32];
        [enc setBuffer:src offset:sOff atIndex:0];
        [enc setBuffer:dst offset:dOff atIndex:1];
        [enc setBytes:&N length:sizeof(N) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 256u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_forward_step(
        id<MTLComputeCommandEncoder> enc,
        uint32_t T,
        uint32_t pos_at,
        bool compute_all_logits,
        bool compute_logits,
        bool capture_dflash,
        bool save_verify_hist
    ) {
        const uint32_t H = cfg.hidden_size; // 2304
        const uint32_t blocks_stride_f32 = max_T * H;
        const size_t   block_bytes = size_t(blocks_stride_f32) * sizeof(float);
        const float    attn_res_scale = 1.0f / std::sqrt(float(H));
        const float    sconv_scale = 1.0f / std::sqrt(float(cfg.sconv_kernel_size + 1));
        const float    dconv_scale = 1.0f / std::sqrt(float(2 * cfg.sconv_kernel_size + 1));
        const float    attn_scale = 1.0f / std::sqrt(float(cfg.head_dim));
        const uint32_t max_dist = std::min(cfg.rel_extent, pos_at + T);

            // 1. Token Embedding + Embed RMSNorm -> hBuf
            {
                EmbedParams ep{
                    T, H, cfg.embed_bits,
                    (H * cfg.embed_bits) / 32u,
                    H / cfg.group_size,
                    cfg.rms_norm_eps
                };
                [enc setComputePipelineState:pso_embed];
                [enc setBuffer:tokenIdsBuf offset:0 atIndex:0];
                [enc setBuffer:weightBuf offset:embed_ref.weight.offset atIndex:1];
                [enc setBuffer:weightBuf offset:embed_ref.scales.offset atIndex:2];
                [enc setBuffer:weightBuf offset:embed_ref.biases.offset atIndex:3];
                [enc setBuffer:weightBuf offset:embed_norm_w.offset atIndex:4];
                [enc setBuffer:hBuf offset:0 atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Active h ping-pong buffer pointer
            id<MTLBuffer> curH = hBuf;
            id<MTLBuffer> nxtH = hNextBuf;
            uint32_t num_blocks = 0;
            bool saved_prelude = false;
            uint32_t prelude_num_blocks = 0;

            // 2. Run all 48 visits inside ONE single compute command encoder!
            for (uint32_t visit = 0; visit < cfg.schedule.size(); ++visit) {
                const uint32_t li = cfg.schedule[visit].first;
                const uint32_t loop_pass = cfg.schedule[visit].second;
                const LayerWeights& lw = layers[li];
                const VisitState& vs = visits[visit];

                // Loop boundary handling (exact match to Inkling2TextModel.__call__)
                if (li == cfg.loop_start && !saved_prelude) {
                    encode_copy_half(enc, curH, 0, preludeHBuf, 0, T * H);
                    prelude_num_blocks = num_blocks; // = 1
                    saved_prelude = true;
                } else if (li == cfg.loop_start) {
                    // Build message bank = [blocks[prelude_num_blocks + 1] (= blocks[2]), unit_rms(curH)]
                    encode_copy_f32(enc, blocksBuf, size_t(prelude_num_blocks + 1) * block_bytes,
                                    bankBuf, 0, T * H);
                    UnitRmsParams urp{T, H, 1e-6f};
                    [enc setComputePipelineState:pso_unit_rms];
                    [enc setBuffer:curH offset:0 atIndex:0];
                    [enc setBuffer:bankBuf offset:block_bytes atIndex:1];
                    [enc setBytes:&urp length:sizeof(urp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // Restore h = preludeH, num_blocks = prelude_num_blocks (blocks[0] untouched!)
                    encode_copy_half(enc, preludeHBuf, 0, curH, 0, T * H);
                    num_blocks = prelude_num_blocks;
                }

                // DFlash2 target feature capture at visits [5, 23, 41]
                if (capture_dflash) {
                    int cap_slot = (visit == 5) ? 0 : (visit == 23) ? 1 : (visit == 41) ? 2 : -1;
                    if (cap_slot >= 0) {
                        encode_copy_half(enc, curH, 0, captureBuf, size_t(cap_slot) * max_T * H * 2, T * H);
                    }
                }

                const bool has_messages = (loop_pass > 0u);
                const size_t hn_slot_offset = size_t(num_blocks) * block_bytes; // where boundary writes h_n

                // 2a. If looped pass (pass 1 or 2), compute messages[T, 4, H] from bank[0..1]
                if (has_messages) {
                    AttnResParams mp{};
                    mp.T = T; mp.H = H; mp.num_blocks = 1; mp.num_queries = 4;
                    mp.blocks_stride = blocks_stride_f32;
                    mp.partial_is_f32 = 1; mp.partial_already_unit = 1;
                    mp.do_norm = 0; mp.want_f32 = 0; mp.want_partial = 0;
                    mp.scale = attn_res_scale; mp.eps = 1e-6f;
                    [enc setComputePipelineState:pso_attn_res];
                    [enc setBuffer:bankBuf offset:0 atIndex:0];
                    [enc setBuffer:bankBuf offset:block_bytes atIndex:1];
                    [enc setBuffer:weightBuf offset:lw.loop_message_query.offset atIndex:2];
                    [enc setBuffer:weightBuf offset:lw.attn_norm_w.offset atIndex:3];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:messagesBuf offset:0 atIndex:5];
                    [enc setBuffer:blocksBuf offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2b. Pre-Attention: AttnRes + (optional loop controller) + RMSNorm -> normOutHalfBuf
                if (li == 0) {
                    // Layer 0: no attn_input, compute xq and hn directly into blocks[0]
                    Layer0PreParams lp{T, H, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_layer0_pre];
                    [enc setBuffer:curH offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.attn_norm_w.offset atIndex:1];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:2];
                    [enc setBuffer:blocksBuf offset:hn_slot_offset atIndex:3];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (!has_messages) {
                    // Fused AttnRes + RMSNorm -> normOutHalfBuf [Q, T, H] (+ h_n into blocks[num_blocks] if boundary)
                    AttnResParams ap{};
                    ap.T = T; ap.H = H; ap.num_blocks = num_blocks;
                    ap.num_queries = lw.sliding ? 1u : 3u;
                    ap.blocks_stride = blocks_stride_f32;
                    ap.partial_is_f32 = 0; ap.partial_already_unit = 0;
                    ap.do_norm = 1; ap.want_f32 = 0;
                    ap.want_partial = lw.is_boundary ? 1u : 0u;
                    ap.scale = attn_res_scale; ap.eps = cfg.rms_norm_eps;
                    [enc setComputePipelineState:pso_attn_res];
                    [enc setBuffer:blocksBuf offset:0 atIndex:0];
                    [enc setBuffer:curH offset:0 atIndex:1];
                    [enc setBuffer:weightBuf offset:lw.attn_input_query.offset atIndex:2];
                    [enc setBuffer:weightBuf offset:lw.attn_norm_w.offset atIndex:3];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:normOutF32Buf offset:0 atIndex:5];
                    [enc setBuffer:blocksBuf offset:hn_slot_offset atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    // Looped pass: AttnRes (unnormalized -> mixedBuf) + loop_down + loop_up_mix_norm -> normOutHalfBuf [3, T, H]
                    AttnResParams ap{};
                    ap.T = T; ap.H = H; ap.num_blocks = num_blocks;
                    ap.num_queries = lw.sliding ? 1u : 3u;
                    ap.blocks_stride = blocks_stride_f32;
                    ap.partial_is_f32 = 0; ap.partial_already_unit = 0;
                    ap.do_norm = 0; ap.want_f32 = 0;
                    ap.want_partial = lw.is_boundary ? 1u : 0u;
                    ap.scale = attn_res_scale; ap.eps = 1e-6f;
                    [enc setComputePipelineState:pso_attn_res];
                    [enc setBuffer:blocksBuf offset:0 atIndex:0];
                    [enc setBuffer:curH offset:0 atIndex:1];
                    [enc setBuffer:weightBuf offset:lw.attn_input_query.offset atIndex:2];
                    [enc setBuffer:weightBuf offset:lw.attn_norm_w.offset atIndex:3];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:mixedBuf offset:0 atIndex:5];
                    [enc setBuffer:blocksBuf offset:hn_slot_offset atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    LoopDownParams ldp{T, H, cfg.gate_rank, 0u, lw.sliding ? 0u : 1u, lw.sliding ? 1u : 3u};
                    [enc setComputePipelineState:pso_loop_down];
                    [enc setBuffer:mixedBuf offset:0 atIndex:0];
                    [enc setBuffer:messagesBuf offset:0 atIndex:1];
                    [enc setBuffer:weightBuf offset:lw.loop_down_t.offset atIndex:2];
                    [enc setBuffer:loopLowBuf offset:0 atIndex:3];
                    [enc setBytes:&ldp length:sizeof(ldp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.gate_rank, 3, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    LoopUpNormParams lup{T, H, cfg.gate_rank, 0u, lw.sliding ? 0u : 1u, lw.sliding ? 1u : 3u,
                                         lw.sliding ? 0u : 1u, 0u, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_loop_up_mix];
                    [enc setBuffer:loopLowBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.loop_gf_t.offset atIndex:1];
                    [enc setBuffer:mixedBuf offset:0 atIndex:2];
                    [enc setBuffer:messagesBuf offset:0 atIndex:3];
                    [enc setBuffer:loopOvBuf offset:0 atIndex:4];
                    [enc setBytes:&lup length:sizeof(lup) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(H / 16u, 3, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_rmsnorm_f2h];
                    [enc setBuffer:loopOvBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.attn_norm_w.offset atIndex:1];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:2];
                    [enc setBuffer:normOutF32Buf offset:0 atIndex:3];
                    [enc setBytes:&lup length:sizeof(lup) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(3, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2c. Attention Projections + K/V Short/Dynamic Conv
                const size_t x_stride_bytes = size_t(T) * H * 2;
                if (lw.sliding) {
                    if (!has_messages) {
                        // Single in_proj [T, 8600] from xq
                        encode_qlinear(enc, normOutHalfBuf, 0, lw.in_proj, qkvProjBuf, 0,
                                       T, H, 8600, 0, 8600, 0, cfg.attn_bits);
                    } else if (T == 1) {
                        // FUSED looped sliding in_proj for T=1: ONE launch reads xq/xk/xv per row!
                        QLinearParams qp{T, H, 8600, 0, 8600, 0, cfg.attn_bits, (H * cfg.attn_bits) / 32u, H / cfg.group_size};
                        [enc setComputePipelineState:pso_qlinear_looped];
                        [enc setBuffer:normOutHalfBuf offset:0 atIndex:0];
                        [enc setBuffer:weightBuf offset:lw.in_proj.weight.offset atIndex:1];
                        [enc setBuffer:weightBuf offset:lw.in_proj.scales.offset atIndex:2];
                        [enc setBuffer:weightBuf offset:lw.in_proj.biases.offset atIndex:3];
                        [enc setBuffer:qkvProjBuf offset:0 atIndex:4];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(8600u, 16u), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (T >= 16 && cfg.attn_bits == 4u && pso_q4_mpp_looped != nil) {
                        // Apple M5 Metal 4 Hardware Neural Accelerator fused looped sliding in_proj!
                        QLinearParams qp{T, H, 8600, 0, 8600, 0, cfg.attn_bits, (H * cfg.attn_bits) / 32u, H / cfg.group_size};
                        [enc setComputePipelineState:pso_q4_mpp_looped];
                        [enc setBuffer:normOutHalfBuf offset:0 atIndex:0];
                        [enc setBuffer:weightBuf offset:lw.in_proj.weight.offset atIndex:1];
                        [enc setBuffer:weightBuf offset:lw.in_proj.scales.offset atIndex:2];
                        [enc setBuffer:weightBuf offset:lw.in_proj.biases.offset atIndex:3];
                        [enc setBuffer:qkvProjBuf offset:0 atIndex:4];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(8600u, 64u), ceil_div(T, 64u), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        // T >= 2: Hardware simdgroup_matrix 8x8 MMA per stream!
                        encode_qlinear(enc, normOutHalfBuf, 0, lw.in_proj, qkvProjBuf, 0,
                                       T, H, 8600, 0, 3072, 0, cfg.attn_bits);
                        encode_qlinear(enc, normOutHalfBuf, x_stride_bytes, lw.in_proj, qkvProjBuf, 0,
                                       T, H, 8600, 3072, 1024, 3072, cfg.attn_bits);
                        encode_qlinear(enc, normOutHalfBuf, 2 * x_stride_bytes, lw.in_proj, qkvProjBuf, 0,
                                       T, H, 8600, 4096, 1024, 4096, cfg.attn_bits);
                        encode_qlinear(enc, normOutHalfBuf, 0, lw.in_proj, qkvProjBuf, 0,
                                       T, H, 8600, 5120, 3480, 5120, cfg.attn_bits);
                    }
                    // Static k_conv -> kConvOutBuf (half) & v_conv -> vConvOutBuf (fp32)
                    const uint32_t sh = (save_verify_hist && T <= max_T_logits) ? 1u : 0u;
                    ShortConvParams kcp{T, 1024, 8600, 3072, 0, 0, 0, sh, sconv_scale};
                    [enc setComputePipelineState:pso_short_conv];
                    [enc setBuffer:qkvProjBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.k_conv.offset atIndex:1];
                    [enc setBuffer:vs.conv_buf offset:vs.off_k atIndex:2];
                    [enc setBuffer:curH offset:0 atIndex:3];
                    [enc setBuffer:kConvOutBuf offset:0 atIndex:4];
                    [enc setBuffer:vConvOutBuf offset:0 atIndex:5];
                    [enc setBuffer:vs.hist_buf offset:vs.hoff_k atIndex:6];
                    [enc setBytes:&kcp length:sizeof(kcp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    ShortConvParams vcp{T, 1024, 8600, 4096, 0, 1, 0, sh, sconv_scale};
                    [enc setComputePipelineState:pso_short_conv];
                    [enc setBuffer:qkvProjBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.v_conv.offset atIndex:1];
                    [enc setBuffer:vs.conv_buf offset:vs.off_v atIndex:2];
                    [enc setBuffer:curH offset:0 atIndex:3];
                    [enc setBuffer:kConvOutBuf offset:0 atIndex:4];
                    [enc setBuffer:vConvOutBuf offset:0 atIndex:5];
                    [enc setBuffer:vs.hist_buf offset:vs.hoff_v atIndex:6];
                    [enc setBytes:&vcp length:sizeof(vcp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    // Full layer: separate q_proj (6552), k_proj (1056), v_proj (1056)
                    encode_qlinear(enc, normOutHalfBuf, 0, lw.q_proj, qkvProjBuf, 0,
                                   T, H, 6552, 0, 6552, 0, cfg.attn_bits);
                    encode_qlinear(enc, normOutHalfBuf, x_stride_bytes, lw.k_proj, kProjBuf, 0,
                                   T, H, 1056, 0, 1056, 0, cfg.attn_bits);
                    encode_qlinear(enc, normOutHalfBuf, 2 * x_stride_bytes, lw.v_proj, vProjBuf, 0,
                                   T, H, 1056, 0, 1056, 0, cfg.attn_bits);

                    const uint32_t sh = (save_verify_hist && T <= max_T_logits) ? 1u : 0u;
                    DynConvParams kdp{T, 1024, 1056, cfg.num_key_value_heads, 0, sh, dconv_scale};
                    [enc setComputePipelineState:pso_dyn_conv];
                    [enc setBuffer:kProjBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.k_static.offset atIndex:1];
                    [enc setBuffer:vs.conv_buf offset:vs.off_k atIndex:2];
                    [enc setBuffer:kConvOutBuf offset:0 atIndex:3];
                    [enc setBuffer:vConvOutBuf offset:0 atIndex:4];
                    [enc setBuffer:vs.hist_buf offset:vs.hoff_k atIndex:5];
                    [enc setBytes:&kdp length:sizeof(kdp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    DynConvParams vdp{T, 1024, 1056, cfg.num_key_value_heads, 1, sh, dconv_scale};
                    [enc setComputePipelineState:pso_dyn_conv];
                    [enc setBuffer:vProjBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.v_static.offset atIndex:1];
                    [enc setBuffer:vs.conv_buf offset:vs.off_v atIndex:2];
                    [enc setBuffer:kConvOutBuf offset:0 atIndex:3];
                    [enc setBuffer:vConvOutBuf offset:0 atIndex:4];
                    [enc setBuffer:vs.hist_buf offset:vs.hoff_v atIndex:5];
                    [enc setBytes:&vdp length:sizeof(vdp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2d. Fused QKV Post (L2 clip + unit-RMS V + log-tau) + Direct KV Cache Store
                {
                    QkvPostStoreParams qp{};
                    qp.T = T;
                    qp.pos_start = pos_at;
                    qp.in_stride = lw.sliding ? 8600u : 6552u;
                    qp.r_col_offset = lw.sliding ? 5120u : 3072u;
                    qp.kv_capacity = vs.kv_cap;
                    qp.is_sliding = lw.sliding ? 1u : 0u;
                    qp.kv_format = vs.kv_format;
                    qp.qk_clip = cfg.qk_l2_clip_threshold;
                    qp.r_clip = cfg.rel_l2_clip_threshold;
                    qp.log_floor = cfg.log_scaling_n_floor;
                    qp.log_alpha = cfg.log_scaling_alpha;
                    [enc setComputePipelineState:pso_qkv_post];
                    [enc setBuffer:qkvProjBuf offset:0 atIndex:0];
                    [enc setBuffer:kConvOutBuf offset:0 atIndex:1];
                    [enc setBuffer:vConvOutBuf offset:0 atIndex:2];
                    [enc setBuffer:weightBuf offset:lw.q_scale.offset atIndex:3];
                    [enc setBuffer:weightBuf offset:lw.r_scale.offset atIndex:4];
                    [enc setBuffer:qBuf offset:0 atIndex:5];
                    [enc setBuffer:rBuf offset:0 atIndex:6];
                    [enc setBuffer:vs.k_cache offset:0 atIndex:7];
                    [enc setBuffer:vs.v_cache offset:0 atIndex:8];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(64, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 2e. Relative Bias Projection (only up to max_dist!)
                {
                    RelProjParams rp{T, max_dist, cfg.rel_extent};
                    [enc setComputePipelineState:pso_rel_proj];
                    [enc setBuffer:rBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.rel_proj.offset atIndex:1];
                    [enc setBuffer:relBuf offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(max_dist, 32u), 24, T)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 2f. Fused Attention + Virtual Sink + Sigmoid Output Gate -> attnGatedBuf [T, 3072]
                {
                    AttnDecodeParams adp{};
                    adp.T = T;
                    adp.pos_start = pos_at;
                    adp.kv_capacity = vs.kv_cap;
                    adp.is_sliding = lw.sliding ? 1u : 0u;
                    adp.kv_format = vs.kv_format;
                    adp.window = lw.sliding ? cfg.sliding_window_size : 0u;
                    adp.rel_extent = cfg.rel_extent;
                    adp.in_stride = lw.sliding ? 8600u : 6552u;
                    adp.gate_col_offset = lw.sliding ? 5504u : 3456u;
                    adp.sink_col_offset = lw.sliding ? 8576u : 6528u;
                    adp.scale = attn_scale;
                    [enc setComputePipelineState:pso_attn_decode];
                    [enc setBuffer:qBuf offset:0 atIndex:0];
                    [enc setBuffer:vs.k_cache offset:0 atIndex:1];
                    [enc setBuffer:vs.v_cache offset:0 atIndex:2];
                    [enc setBuffer:relBuf offset:0 atIndex:3];
                    [enc setBuffer:qkvProjBuf offset:0 atIndex:4];
                    [enc setBuffer:attnGatedBuf offset:0 atIndex:5];
                    [enc setBytes:&adp length:sizeof(adp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(24, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // Boundary layers push h_n into blocks BEFORE post-attention MLP AttnRes!
                if (lw.is_boundary) {
                    num_blocks += 1;
                }

                // 2g. o_proj -> oProjOutBuf [T, 2304]
                encode_qlinear(enc, attnGatedBuf, 0, lw.o_proj, oProjOutBuf, 0,
                               T, 3072, H, 0, H, 0, cfg.attn_bits);

                // 2h. attn_conv + (residual = h if !is_boundary else None) -> residualBuf (fp32)
                {
                    const uint32_t sh = (save_verify_hist && T <= max_T_logits) ? 1u : 0u;
                    ShortConvParams acp{T, H, H, 0, lw.is_boundary ? 0u : 1u, 1, 0, sh, sconv_scale};
                    [enc setComputePipelineState:pso_short_conv];
                    [enc setBuffer:oProjOutBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.attn_conv.offset atIndex:1];
                    [enc setBuffer:vs.conv_buf offset:vs.off_attn atIndex:2];
                    [enc setBuffer:curH offset:0 atIndex:3];
                    [enc setBuffer:oProjOutBuf offset:0 atIndex:4];
                    [enc setBuffer:residualBuf offset:0 atIndex:5];
                    [enc setBuffer:vs.hist_buf offset:vs.hoff_attn atIndex:6];
                    [enc setBytes:&acp length:sizeof(acp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2i. MLP AttnRes + (optional loop controller m=3) + MLP RMSNorm -> normOutHalfBuf & normOutF32Buf
                if (!has_messages) {
                    AttnResParams mp{};
                    mp.T = T; mp.H = H; mp.num_blocks = num_blocks; mp.num_queries = 1;
                    mp.blocks_stride = blocks_stride_f32;
                    mp.partial_is_f32 = 1; mp.partial_already_unit = 0;
                    mp.do_norm = 1; mp.want_f32 = 1; mp.want_partial = 0;
                    mp.scale = attn_res_scale; mp.eps = cfg.rms_norm_eps;
                    [enc setComputePipelineState:pso_attn_res];
                    [enc setBuffer:blocksBuf offset:0 atIndex:0];
                    [enc setBuffer:residualBuf offset:0 atIndex:1];
                    [enc setBuffer:weightBuf offset:lw.mlp_input_query.offset atIndex:2];
                    [enc setBuffer:weightBuf offset:lw.mlp_norm_w.offset atIndex:3];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:normOutF32Buf offset:0 atIndex:5];
                    [enc setBuffer:blocksBuf offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    AttnResParams mp{};
                    mp.T = T; mp.H = H; mp.num_blocks = num_blocks; mp.num_queries = 1;
                    mp.blocks_stride = blocks_stride_f32;
                    mp.partial_is_f32 = 1; mp.partial_already_unit = 0;
                    mp.do_norm = 0; mp.want_f32 = 0; mp.want_partial = 0;
                    mp.scale = attn_res_scale; mp.eps = 1e-6f;
                    [enc setComputePipelineState:pso_attn_res];
                    [enc setBuffer:blocksBuf offset:0 atIndex:0];
                    [enc setBuffer:residualBuf offset:0 atIndex:1];
                    [enc setBuffer:weightBuf offset:lw.mlp_input_query.offset atIndex:2];
                    [enc setBuffer:weightBuf offset:lw.mlp_norm_w.offset atIndex:3];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:mixedBuf offset:0 atIndex:5];
                    [enc setBuffer:blocksBuf offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    LoopDownParams ldp{T, H, cfg.gate_rank, 3u, 0u, 1u};
                    [enc setComputePipelineState:pso_loop_down];
                    [enc setBuffer:mixedBuf offset:0 atIndex:0];
                    [enc setBuffer:messagesBuf offset:0 atIndex:1];
                    [enc setBuffer:weightBuf offset:lw.loop_down_t.offset atIndex:2];
                    [enc setBuffer:loopLowBuf offset:0 atIndex:3];
                    [enc setBytes:&ldp length:sizeof(ldp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.gate_rank, 1, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    LoopUpNormParams lup{T, H, cfg.gate_rank, 3u, 0u, 1u, 0u, 1u, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_loop_up_mix];
                    [enc setBuffer:loopLowBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.loop_gf_t.offset atIndex:1];
                    [enc setBuffer:mixedBuf offset:0 atIndex:2];
                    [enc setBuffer:messagesBuf offset:0 atIndex:3];
                    [enc setBuffer:loopOvBuf offset:0 atIndex:4];
                    [enc setBytes:&lup length:sizeof(lup) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(H / 16u, 1, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_rmsnorm_f2h];
                    [enc setBuffer:loopOvBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.mlp_norm_w.offset atIndex:1];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:2];
                    [enc setBuffer:normOutF32Buf offset:0 atIndex:3];
                    [enc setBytes:&lup length:sizeof(lup) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2j. Parallel FP32 Router GEMV (32 TGs) + 1-SG Sigmoid/Bias Top-8
                {
                    RouterParams rp{T, H, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale};
                    [enc setComputePipelineState:pso_router_gemv];
                    [enc setBuffer:normOutF32Buf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.router_weight.offset atIndex:1];
                    [enc setBuffer:routerLogitsBuf offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.n_routed_experts / 4u, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_router_select];
                    [enc setBuffer:routerLogitsBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lw.router_bias.offset atIndex:1];
                    [enc setBuffer:routerIndsBuf offset:0 atIndex:2];
                    [enc setBuffer:routerWeightsBuf offset:0 atIndex:3];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 2k. Pure Metal v4 2/3-bit MoE (or Basalt Superblock Layout v2!) + Fused MLP Short-Conv + Residual -> nxtH
                const uint32_t sh_mlp = (save_verify_hist && T <= max_T_logits) ? 1u : 0u;
                MoeParams moep{T, sh_mlp, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, sconv_scale};
                const bool use_sb = (cfg.layout_version >= 2u && cfg.expert_bits == 3u);
                if (T == 1) {
                    const uint32_t w13_gx = (cfg.expert_bits == 2u) ? 144u : 72u;
                    const uint32_t w2_gx  = (cfg.expert_bits == 2u) ? 288u : 144u;
                    [enc setComputePipelineState:pso_moe_w13_t1];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:0];
                    if (use_sb) {
                        [enc setBuffer:weightBuf offset:lw.w13_sb.offset atIndex:1];
                        [enc setBuffer:routerIndsBuf offset:0 atIndex:2];
                        [enc setBuffer:moeActBuf offset:0 atIndex:3];
                        [enc setBytes:&moep length:sizeof(moep) atIndex:4];
                    } else {
                        [enc setBuffer:weightBuf offset:lw.w13.weight.offset atIndex:1];
                        [enc setBuffer:weightBuf offset:lw.w13.scales.offset atIndex:2];
                        [enc setBuffer:weightBuf offset:lw.w13.biases.offset atIndex:3];
                        [enc setBuffer:routerIndsBuf offset:0 atIndex:4];
                        [enc setBuffer:moeActBuf offset:0 atIndex:5];
                        [enc setBytes:&moep length:sizeof(moep) atIndex:6];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(w13_gx, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w2_conv_t1];
                    [enc setBuffer:moeActBuf offset:0 atIndex:0];
                    if (use_sb) {
                        [enc setBuffer:weightBuf offset:lw.w2_sb.offset atIndex:1];
                        [enc setBuffer:routerIndsBuf offset:0 atIndex:2];
                        [enc setBuffer:routerWeightsBuf offset:0 atIndex:3];
                        [enc setBuffer:weightBuf offset:lw.mlp_conv.offset atIndex:4];
                        [enc setBuffer:vs.conv_buf offset:vs.off_mlp atIndex:5];
                        [enc setBuffer:residualBuf offset:0 atIndex:6];
                        [enc setBuffer:nxtH offset:0 atIndex:7];
                        [enc setBytes:&moep length:sizeof(moep) atIndex:8];
                    } else {
                        [enc setBuffer:weightBuf offset:lw.w2.weight.offset atIndex:1];
                        [enc setBuffer:weightBuf offset:lw.w2.scales.offset atIndex:2];
                        [enc setBuffer:weightBuf offset:lw.w2.biases.offset atIndex:3];
                        [enc setBuffer:routerIndsBuf offset:0 atIndex:4];
                        [enc setBuffer:routerWeightsBuf offset:0 atIndex:5];
                        [enc setBuffer:weightBuf offset:lw.mlp_conv.offset atIndex:6];
                        [enc setBuffer:vs.conv_buf offset:vs.off_mlp atIndex:7];
                        [enc setBuffer:residualBuf offset:0 atIndex:8];
                        [enc setBuffer:nxtH offset:0 atIndex:9];
                        [enc setBytes:&moep length:sizeof(moep) atIndex:10];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(w2_gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    const uint32_t max_segs = std::min(T * 8u, 128u + T * 2u);
                    [enc setComputePipelineState:pso_moe_build_segs];
                    [enc setBuffer:routerIndsBuf offset:0 atIndex:0];
                    [enc setBuffer:segExpIdsBuf offset:0 atIndex:1];
                    [enc setBuffer:segStartsBuf offset:0 atIndex:2];
                    [enc setBuffer:segEndsBuf offset:0 atIndex:3];
                    [enc setBuffer:segTokIdsBuf offset:0 atIndex:4];
                    [enc setBuffer:segPairOutBuf offset:0 atIndex:5];
                    [enc setBuffer:segMetaBuf offset:0 atIndex:6];
                    [enc setBytes:&T length:sizeof(T) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w13_grp];
                    [enc setBuffer:normOutHalfBuf offset:0 atIndex:0];
                    if (use_sb) {
                        [enc setBuffer:weightBuf offset:lw.w13_sb.offset atIndex:1];
                        [enc setBuffer:segExpIdsBuf offset:0 atIndex:2];
                        [enc setBuffer:segStartsBuf offset:0 atIndex:3];
                        [enc setBuffer:segEndsBuf offset:0 atIndex:4];
                        [enc setBuffer:segTokIdsBuf offset:0 atIndex:5];
                        [enc setBuffer:segPairOutBuf offset:0 atIndex:6];
                        [enc setBuffer:segMetaBuf offset:0 atIndex:7];
                        [enc setBuffer:moeActBuf offset:0 atIndex:8];
                        [enc setBytes:&moep length:sizeof(moep) atIndex:9];
                    } else {
                        [enc setBuffer:weightBuf offset:lw.w13.weight.offset atIndex:1];
                        [enc setBuffer:weightBuf offset:lw.w13.scales.offset atIndex:2];
                        [enc setBuffer:weightBuf offset:lw.w13.biases.offset atIndex:3];
                        [enc setBuffer:segExpIdsBuf offset:0 atIndex:4];
                        [enc setBuffer:segStartsBuf offset:0 atIndex:5];
                        [enc setBuffer:segEndsBuf offset:0 atIndex:6];
                        [enc setBuffer:segTokIdsBuf offset:0 atIndex:7];
                        [enc setBuffer:segPairOutBuf offset:0 atIndex:8];
                        [enc setBuffer:segMetaBuf offset:0 atIndex:9];
                        [enc setBuffer:moeActBuf offset:0 atIndex:10];
                        [enc setBytes:&moep length:sizeof(moep) atIndex:11];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(72, max_segs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w2_grp];
                    [enc setBuffer:moeActBuf offset:0 atIndex:0];
                    if (use_sb) {
                        [enc setBuffer:weightBuf offset:lw.w2_sb.offset atIndex:1];
                        [enc setBuffer:segExpIdsBuf offset:0 atIndex:2];
                        [enc setBuffer:segStartsBuf offset:0 atIndex:3];
                        [enc setBuffer:segEndsBuf offset:0 atIndex:4];
                        [enc setBuffer:segPairOutBuf offset:0 atIndex:5];
                        [enc setBuffer:segMetaBuf offset:0 atIndex:6];
                        [enc setBuffer:moeZBuf offset:0 atIndex:7];
                    } else {
                        [enc setBuffer:weightBuf offset:lw.w2.weight.offset atIndex:1];
                        [enc setBuffer:weightBuf offset:lw.w2.scales.offset atIndex:2];
                        [enc setBuffer:weightBuf offset:lw.w2.biases.offset atIndex:3];
                        [enc setBuffer:segExpIdsBuf offset:0 atIndex:4];
                        [enc setBuffer:segStartsBuf offset:0 atIndex:5];
                        [enc setBuffer:segEndsBuf offset:0 atIndex:6];
                        [enc setBuffer:segPairOutBuf offset:0 atIndex:7];
                        [enc setBuffer:segMetaBuf offset:0 atIndex:8];
                        [enc setBuffer:moeZBuf offset:0 atIndex:9];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(144, max_segs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_sum_conv];
                    [enc setBuffer:moeZBuf offset:0 atIndex:0];
                    [enc setBuffer:routerWeightsBuf offset:0 atIndex:1];
                    [enc setBuffer:weightBuf offset:lw.mlp_conv.offset atIndex:2];
                    [enc setBuffer:vs.conv_buf offset:vs.off_mlp atIndex:3];
                    [enc setBuffer:residualBuf offset:0 atIndex:4];
                    [enc setBuffer:nxtH offset:0 atIndex:5];
                    [enc setBuffer:vs.hist_buf offset:vs.hoff_mlp atIndex:6];
                    [enc setBytes:&moep length:sizeof(moep) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                std::swap(curH, nxtH);
            }

            // 3. Final Readout: AttnRes(blocks[0..3], unit_rms(curH)) + final norm -> finalHiddenBuf
            {
                AttnResParams fp{};
                fp.T = T; fp.H = H; fp.num_blocks = num_blocks; fp.num_queries = 1;
                fp.blocks_stride = blocks_stride_f32;
                fp.partial_is_f32 = 0; fp.partial_already_unit = 0;
                fp.do_norm = 1; fp.want_f32 = 0; fp.want_partial = 0;
                fp.scale = attn_res_scale; fp.eps = cfg.rms_norm_eps;
                [enc setComputePipelineState:pso_attn_res];
                [enc setBuffer:blocksBuf offset:0 atIndex:0];
                [enc setBuffer:curH offset:0 atIndex:1];
                [enc setBuffer:weightBuf offset:final_input_query.offset atIndex:2];
                [enc setBuffer:weightBuf offset:final_norm_w.offset atIndex:3];
                [enc setBuffer:finalHiddenBuf offset:0 atIndex:4];
                [enc setBuffer:normOutF32Buf offset:0 atIndex:5];
                [enc setBuffer:blocksBuf offset:0 atIndex:6];
                [enc setBytes:&fp length:sizeof(fp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (capture_dflash) {
                encode_copy_half(enc, finalHiddenBuf, 0, captureBuf, size_t(3) * max_T * H * 2, T * H);
            }

            // 4. LM Head + Softcap(30.0) + GPU Argmax
            uint32_t T_out = 0;
            if (compute_logits) {
                T_out = compute_all_logits ? T : 1u;
                if (T_out > max_T_logits) {
                    throw std::runtime_error("compute_all_logits T > max_T_logits (" + std::to_string(max_T_logits) + ")");
                }
                LmHeadParams lmp{};
                lmp.T = T;
                lmp.K = H;
                lmp.unpadded_vocab = cfg.unpadded_vocab_size;
                lmp.bits = cfg.head_bits;
                lmp.wpr = (H * cfg.head_bits) / 32u;
                lmp.gpr = H / cfg.group_size;
                lmp.softcap = cfg.final_logit_softcapping;
                lmp.only_last_token = compute_all_logits ? 0u : 1u;

                if (compute_all_logits && T > 1) {
                    if (cfg.head_bits == 4u) {
                        [enc setComputePipelineState:pso_lm_head_q4_sgmm];
                        [enc setBuffer:finalHiddenBuf offset:0 atIndex:0];
                        [enc setBuffer:weightBuf offset:lm_head_ref.weight.offset atIndex:1];
                        [enc setBuffer:weightBuf offset:lm_head_ref.scales.offset atIndex:2];
                        [enc setBuffer:weightBuf offset:lm_head_ref.biases.offset atIndex:3];
                        [enc setBuffer:logitsBuf offset:0 atIndex:4];
                        [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(cfg.unpadded_vocab_size, 32u), ceil_div(T, 8u), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_lm_head_batched];
                        [enc setBuffer:finalHiddenBuf offset:0 atIndex:0];
                        [enc setBuffer:weightBuf offset:lm_head_ref.weight.offset atIndex:1];
                        [enc setBuffer:weightBuf offset:lm_head_ref.scales.offset atIndex:2];
                        [enc setBuffer:weightBuf offset:lm_head_ref.biases.offset atIndex:3];
                        [enc setBuffer:logitsBuf offset:0 atIndex:4];
                        [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(cfg.unpadded_vocab_size, 16u), ceil_div(T, 8u), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    [enc setComputePipelineState:pso_lm_head];
                    [enc setBuffer:finalHiddenBuf offset:0 atIndex:0];
                    [enc setBuffer:weightBuf offset:lm_head_ref.weight.offset atIndex:1];
                    [enc setBuffer:weightBuf offset:lm_head_ref.scales.offset atIndex:2];
                    [enc setBuffer:weightBuf offset:lm_head_ref.biases.offset atIndex:3];
                    [enc setBuffer:logitsBuf offset:0 atIndex:4];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(cfg.unpadded_vocab_size, 16u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                ArgmaxParams amp{T_out, cfg.unpadded_vocab_size};
                [enc setComputePipelineState:pso_argmax1];
                [enc setBuffer:logitsBuf offset:0 atIndex:0];
                [enc setBuffer:argmaxPartValBuf offset:0 atIndex:1];
                [enc setBuffer:argmaxPartIdxBuf offset:0 atIndex:2];
                [enc setBytes:&amp length:sizeof(amp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, T_out, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_argmax2];
                [enc setBuffer:argmaxPartValBuf offset:0 atIndex:0];
                [enc setBuffer:argmaxPartIdxBuf offset:0 atIndex:1];
                [enc setBuffer:argmaxOutBuf offset:0 atIndex:2];
                [enc setBytes:&amp length:sizeof(amp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
    }

    NativeStepStats run_forward_chunk(
        const int32_t* toks,
        uint32_t T,
        bool compute_all_logits,
        bool compute_logits,
        bool capture_dflash,
        bool save_verify_hist = false
    ) {
        if (T == 0 || T > max_T) {
            throw std::runtime_error("Chunk T out of range (1.." + std::to_string(max_T) + ")");
        }
        if (cur_pos + T > max_seq) {
            throw std::runtime_error("Sequence length exceeded max_seq_len=" + std::to_string(max_seq));
        }

        const auto t_wall0 = std::chrono::steady_clock::now();
        std::memcpy(tokenIdsBuf.contents, toks, T * sizeof(int32_t));
        const uint32_t T_out = compute_logits ? (compute_all_logits ? T : 1u) : 0u;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_forward_step(enc, T, cur_pos, compute_all_logits, compute_logits, capture_dflash, save_verify_hist);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (cb.error != nil) {
                throw std::runtime_error(std::string("Metal execution error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }

            cur_pos += T;

            const auto t_wall1 = std::chrono::steady_clock::now();
            NativeStepStats st;
            st.wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
            st.gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            if (compute_logits && T_out > 0) {
                const int32_t* ids = reinterpret_cast<const int32_t*>(argmaxOutBuf.contents);
                st.next_token = ids[T_out - 1];
            }
            return st;
        }
    }
};

Inkling2NativeEngine::Inkling2NativeEngine(
    const std::string& pack_path,
    const std::string& shader_path,
    uint32_t max_seq_len,
    uint32_t max_batch_tokens,
    uint32_t full_kv_format
) : impl_(std::make_unique<Impl>()) {
    impl_->max_seq = max_seq_len;
    impl_->max_T = max_batch_tokens;
    impl_->full_kv_format = std::min(full_kv_format, 2u);
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) throw std::runtime_error("No Metal GPU device available");
    impl_->queue = [impl_->device newCommandQueue];
    impl_->load_pack(pack_path);
    impl_->compile_shaders(shader_path);
    impl_->alloc_arena();
}

Inkling2NativeEngine::~Inkling2NativeEngine() = default;

void Inkling2NativeEngine::reset() {
    impl_->cur_pos = 0;
    impl_->df_ctx_pos = 0;
    impl_->boundary_snap_pos = 0;
    impl_->cached_tokens.clear();
    for (auto& vs : impl_->visits) {
        std::memset(vs.conv_buf.contents, 0, vs.total_conv_bytes);
    }
}

NativeStepStats Inkling2NativeEngine::forward(
    const std::vector<int32_t>& token_ids,
    bool compute_all_logits,
    bool capture_dflash_features
) {
    if (token_ids.empty()) return {};
    if (token_ids.size() <= impl_->max_T) {
        return impl_->run_forward_chunk(
            token_ids.data(),
            static_cast<uint32_t>(token_ids.size()),
            compute_all_logits,
            true,
            capture_dflash_features
        );
    }
    // Chunked prefill for long prompts
    NativeStepStats total;
    size_t offset = 0;
    while (offset < token_ids.size()) {
        uint32_t chunk = static_cast<uint32_t>(
            std::min<size_t>(impl_->max_T, token_ids.size() - offset));
        bool is_last = (offset + chunk == token_ids.size());
        auto st = impl_->run_forward_chunk(
            token_ids.data() + offset,
            chunk,
            is_last && compute_all_logits,
            is_last,
            is_last && capture_dflash_features
        );
        total.wall_ms += st.wall_ms;
        total.gpu_ms += st.gpu_ms;
        if (is_last) total.next_token = st.next_token;
        offset += chunk;
    }
    return total;
}

NativeStepStats Inkling2NativeEngine::decode_one(int32_t token_id, bool capture_dflash_features) {
    return impl_->run_forward_chunk(&token_id, 1, false, true, capture_dflash_features);
}

void Inkling2NativeEngine::save_conv_snapshot() {
    for (size_t v = 0; v < impl_->visits.size(); ++v) {
        auto& vs = impl_->visits[v];
        impl_->conv_snapshots[v].resize(vs.total_conv_bytes);
        std::memcpy(impl_->conv_snapshots[v].data(), vs.conv_buf.contents, vs.total_conv_bytes);
    }
}

void Inkling2NativeEngine::rollback_to(uint32_t new_pos) {
    impl_->cur_pos = new_pos;
    for (size_t v = 0; v < impl_->visits.size(); ++v) {
        if (!impl_->conv_snapshots[v].empty()) {
            std::memcpy(impl_->visits[v].conv_buf.contents,
                        impl_->conv_snapshots[v].data(),
                        impl_->visits[v].total_conv_bytes);
        }
    }
}

std::vector<float> Inkling2NativeEngine::get_logits(uint32_t t_idx) const {
    const uint32_t V = impl_->cfg.unpadded_vocab_size;
    std::vector<float> out(V);
    const float* src = reinterpret_cast<const float*>(impl_->logitsBuf.contents) + size_t(t_idx) * V;
    std::memcpy(out.data(), src, V * sizeof(float));
    return out;
}

std::vector<float> Inkling2NativeEngine::get_captured_features(uint32_t T) const {
    const uint32_t H = impl_->cfg.hidden_size;
    std::vector<float> out(4 * size_t(T) * H);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(impl_->captureBuf.contents);
    for (uint32_t c = 0; c < 4; ++c) {
        const uint16_t* csrc = src + size_t(c) * impl_->max_T * H;
        float* cdst = out.data() + size_t(c) * T * H;
        for (size_t i = 0; i < size_t(T) * H; ++i) {
            cdst[i] = fp16_to_f32(csrc[i]);
        }
    }
    return out;
}

std::vector<float> Inkling2NativeEngine::get_last_hidden(uint32_t T) const {
    const uint32_t H = impl_->cfg.hidden_size;
    std::vector<float> out(size_t(T) * H);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(impl_->finalHiddenBuf.contents);
    for (size_t i = 0; i < size_t(T) * H; ++i) {
        out[i] = fp16_to_f32(src[i]);
    }
    return out;
}

NativeBenchStats Inkling2NativeEngine::generate_greedy(
    const std::vector<int32_t>& prompt_tokens,
    uint32_t max_new_tokens,
    bool stop_on_eos
) {
    reset();
    NativeBenchStats res;
    res.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    res.output_tokens.reserve(max_new_tokens);

    auto pre = forward(prompt_tokens, false, false);
    res.prefill_ms = pre.wall_ms;
    res.prefill_tps = res.prompt_tokens / (res.prefill_ms / 1000.0);

    int32_t tok = pre.next_token;
    res.output_tokens.push_back(tok);

    const auto t_dec0 = std::chrono::steady_clock::now();
    double gpu_sum = 0.0;
    uint32_t dec_steps = 0;

    for (uint32_t step = 1; step < max_new_tokens; ++step) {
        if (stop_on_eos && tok == static_cast<int32_t>(impl_->cfg.eos_token_id)) break;
        auto st = decode_one(tok, false);
        gpu_sum += st.gpu_ms;
        dec_steps += 1;
        tok = st.next_token;
        res.output_tokens.push_back(tok);
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    res.generated_tokens = static_cast<uint32_t>(res.output_tokens.size());
    res.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    res.decode_tps = (dec_steps > 0) ? (dec_steps / (res.decode_ms / 1000.0)) : 0.0;
    res.avg_gpu_ms = (dec_steps > 0) ? (gpu_sum / dec_steps) : 0.0;
    return res;
}

NativeBenchStats Inkling2NativeEngine::generate_multistep_greedy(
    const std::vector<int32_t>& prompt_tokens,
    uint32_t max_new_tokens,
    uint32_t steps_per_cb,
    bool stop_on_eos
) {
    reset();
    auto& d = *impl_;
    steps_per_cb = std::max(1u, std::min(steps_per_cb, 16u));

    NativeBenchStats res;
    res.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    res.output_tokens.reserve(max_new_tokens);

    auto pre = forward(prompt_tokens, false, false);
    res.prefill_ms = pre.wall_ms;
    res.prefill_tps = (res.prefill_ms > 0.0) ? (res.prompt_tokens / (res.prefill_ms / 1000.0)) : 0.0;

    int32_t tok = pre.next_token;
    res.output_tokens.push_back(tok);

    const auto t_dec0 = std::chrono::steady_clock::now();
    double gpu_sum = 0.0;
    uint32_t dec_steps = 0;

    while (res.output_tokens.size() < max_new_tokens) {
        if (stop_on_eos && tok == static_cast<int32_t>(d.cfg.eos_token_id)) break;
        uint32_t rem = max_new_tokens - static_cast<uint32_t>(res.output_tokens.size());
        uint32_t max_fit = (d.cur_pos < d.max_seq) ? (d.max_seq - d.cur_pos) : 0u;
        uint32_t K = std::min({steps_per_cb, rem, max_fit});
        if (K == 0) break;

        // Seed initial token once; GPU chains steps 0..K-1 with ZERO host synchronization!
        reinterpret_cast<int32_t*>(d.tokenIdsBuf.contents)[0] = tok;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [d.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (uint32_t s = 0; s < K; ++s) {
                d.encode_forward_step(enc, 1u, d.cur_pos + s, false, true, false, false);
                [enc setComputePipelineState:d.pso_step_commit];
                [enc setBuffer:d.argmaxOutBuf offset:0 atIndex:0];
                [enc setBuffer:d.tokenIdsBuf offset:0 atIndex:1];
                [enc setBuffer:d.gpuTokenRingBuf offset:0 atIndex:2];
                [enc setBytes:&s length:sizeof(s) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error != nil) {
                throw std::runtime_error(std::string("Metal multistep error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            gpu_sum += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }

        d.cur_pos += K;
        const int32_t* ring = reinterpret_cast<const int32_t*>(d.gpuTokenRingBuf.contents);
        bool hit_eos = false;
        for (uint32_t s = 0; s < K; ++s) {
            tok = ring[s];
            res.output_tokens.push_back(tok);
            dec_steps += 1;
            if (stop_on_eos && tok == static_cast<int32_t>(d.cfg.eos_token_id)) {
                hit_eos = true;
                break;
            }
        }
        if (hit_eos) break;
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    res.generated_tokens = static_cast<uint32_t>(res.output_tokens.size());
    res.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    res.decode_tps = (dec_steps > 0) ? (dec_steps / (res.decode_ms / 1000.0)) : 0.0;
    res.avg_gpu_ms = (dec_steps > 0) ? (gpu_sum / dec_steps) : 0.0;
    return res;
}

uint32_t Inkling2NativeEngine::current_pos() const { return impl_->cur_pos; }
uint32_t Inkling2NativeEngine::max_seq_len() const { return impl_->max_seq; }
uint32_t Inkling2NativeEngine::full_kv_format() const { return impl_->full_kv_format; }
size_t Inkling2NativeEngine::kv_cache_bytes() const { return impl_->total_kv_bytes; }
const Inkling2Config& Inkling2NativeEngine::config() const { return impl_->cfg; }

std::string Inkling2NativeEngine::profile_decode_step(int32_t token_id) {
    // Micro-profile every kernel family in isolated command buffers across all 48 visits
    // (using current live router inds & caches) to pinpoint every 0.1 ms!
    auto& d = *impl_;
    const uint32_t T = 1;
    const uint32_t H = d.cfg.hidden_size;
    const uint32_t blocks_stride_f32 = d.max_T * H;
    const size_t block_bytes = size_t(blocks_stride_f32) * sizeof(float);
    const float attn_res_scale = 1.0f / std::sqrt(float(H));
    const float sconv_scale = 1.0f / std::sqrt(float(d.cfg.sconv_kernel_size + 1));
    const float dconv_scale = 1.0f / std::sqrt(float(2 * d.cfg.sconv_kernel_size + 1));
    const float attn_scale = 1.0f / std::sqrt(float(d.cfg.head_dim));
    const uint32_t max_dist = std::min(d.cfg.rel_extent, std::max(1u, d.cur_pos));

    auto time_cb = [&](auto&& fn) -> double {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [d.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
    };

    double ms_attn_res = 0, ms_loop = 0, ms_qproj = 0, ms_oproj = 0;
    double ms_convs = 0, ms_qkv_rel_attn = 0, ms_router = 0;
    double ms_moe_w13 = 0, ms_moe_w2 = 0, ms_lm_head = 0, ms_argmax = 0;

    // Seed router indices with realistic step first
    decode_one(token_id, false);

    // Profile each category batched across all 48 visits (so CB overhead is ~0.05 ms total per category!)
    ms_attn_res = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (uint32_t v = 0; v < 48; ++v) {
            const auto& lw = d.layers[d.cfg.schedule[v].first];
            if (d.cfg.schedule[v].first == 0) continue;
            AttnResParams ap{T, H, 2, lw.sliding ? 1u : 3u, blocks_stride_f32, 0, 0, 1, 0, 0, attn_res_scale, d.cfg.rms_norm_eps};
            [enc setComputePipelineState:d.pso_attn_res];
            [enc setBuffer:d.blocksBuf offset:0 atIndex:0];
            [enc setBuffer:d.hBuf offset:0 atIndex:1];
            [enc setBuffer:d.weightBuf offset:lw.attn_input_query.offset atIndex:2];
            [enc setBuffer:d.weightBuf offset:lw.attn_norm_w.offset atIndex:3];
            [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:4];
            [enc setBuffer:d.normOutF32Buf offset:0 atIndex:5];
            [enc setBuffer:d.blocksBuf offset:0 atIndex:6];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            // MLP AttnRes too
            ap.num_queries = 1; ap.partial_is_f32 = 1; ap.want_f32 = 1;
            [enc setBuffer:d.residualBuf offset:0 atIndex:1];
            [enc setBuffer:d.weightBuf offset:lw.mlp_input_query.offset atIndex:2];
            [enc setBuffer:d.weightBuf offset:lw.mlp_norm_w.offset atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    });

    ms_loop = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (uint32_t v = 0; v < 48; ++v) {
            if (d.cfg.schedule[v].second == 0) continue;
            const auto& lw = d.layers[d.cfg.schedule[v].first];
            // messages + attn loop (3) + mlp loop (1)
            LoopDownParams ldp{T, H, d.cfg.gate_rank, 0u, lw.sliding ? 0u : 1u, lw.sliding ? 1u : 3u};
            [enc setComputePipelineState:d.pso_loop_down];
            [enc setBuffer:d.mixedBuf offset:0 atIndex:0];
            [enc setBuffer:d.messagesBuf offset:0 atIndex:1];
            [enc setBuffer:d.weightBuf offset:lw.loop_down_t.offset atIndex:2];
            [enc setBuffer:d.loopLowBuf offset:0 atIndex:3];
            [enc setBytes:&ldp length:sizeof(ldp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(d.cfg.gate_rank, 3, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ldp.m0 = 3u; ldp.xq_multi = 0u; ldp.xq_stride = 1u;
            [enc setBytes:&ldp length:sizeof(ldp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(d.cfg.gate_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            LoopUpNormParams lup{T, H, d.cfg.gate_rank, 0u, lw.sliding ? 0u : 1u, lw.sliding ? 1u : 3u, lw.sliding ? 0u : 1u, 0u, d.cfg.rms_norm_eps};
            [enc setComputePipelineState:d.pso_loop_up_mix];
            [enc setBuffer:d.loopLowBuf offset:0 atIndex:0];
            [enc setBuffer:d.weightBuf offset:lw.loop_gf_t.offset atIndex:1];
            [enc setBuffer:d.mixedBuf offset:0 atIndex:2];
            [enc setBuffer:d.messagesBuf offset:0 atIndex:3];
            [enc setBuffer:d.loopOvBuf offset:0 atIndex:4];
            [enc setBytes:&lup length:sizeof(lup) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(H / 16u, 3, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            lup.m0 = 3u; lup.xq_multi = 0u; lup.xq_stride = 1u;
            [enc setBytes:&lup length:sizeof(lup) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(H / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    });

    ms_qproj = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (uint32_t v = 0; v < 48; ++v) {
            const auto& lw = d.layers[d.cfg.schedule[v].first];
            if (lw.sliding) {
                d.encode_qlinear(enc, d.normOutHalfBuf, 0, lw.in_proj, d.qkvProjBuf, 0, 1, H, 8600, 0, 8600, 0, d.cfg.attn_bits);
            } else {
                d.encode_qlinear(enc, d.normOutHalfBuf, 0, lw.q_proj, d.qkvProjBuf, 0, 1, H, 6552, 0, 6552, 0, d.cfg.attn_bits);
                d.encode_qlinear(enc, d.normOutHalfBuf, 0, lw.k_proj, d.kProjBuf, 0, 1, H, 1056, 0, 1056, 0, d.cfg.attn_bits);
                d.encode_qlinear(enc, d.normOutHalfBuf, 0, lw.v_proj, d.vProjBuf, 0, 1, H, 1056, 0, 1056, 0, d.cfg.attn_bits);
            }
        }
    });

    ms_oproj = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (uint32_t v = 0; v < 48; ++v) {
            const auto& lw = d.layers[d.cfg.schedule[v].first];
            d.encode_qlinear(enc, d.attnGatedBuf, 0, lw.o_proj, d.oProjOutBuf, 0, 1, 3072, H, 0, H, 0, d.cfg.attn_bits);
        }
    });

    ms_qkv_rel_attn = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (uint32_t v = 0; v < 48; ++v) {
            const auto& lw = d.layers[d.cfg.schedule[v].first];
            const auto& vs = d.visits[v];
            RelProjParams rp{1, max_dist, d.cfg.rel_extent};
            [enc setComputePipelineState:d.pso_rel_proj];
            [enc setBuffer:d.rBuf offset:0 atIndex:0];
            [enc setBuffer:d.weightBuf offset:lw.rel_proj.offset atIndex:1];
            [enc setBuffer:d.relBuf offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(max_dist, 32u), 24, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            AttnDecodeParams adp{1, d.cur_pos - 1, vs.kv_cap, lw.sliding ? 1u : 0u, vs.kv_format, lw.sliding ? d.cfg.sliding_window_size : 0u,
                                 d.cfg.rel_extent, lw.sliding ? 8600u : 6552u, lw.sliding ? 5504u : 3456u, lw.sliding ? 8576u : 6528u, attn_scale};
            [enc setComputePipelineState:d.pso_attn_decode];
            [enc setBuffer:d.qBuf offset:0 atIndex:0];
            [enc setBuffer:vs.k_cache offset:0 atIndex:1];
            [enc setBuffer:vs.v_cache offset:0 atIndex:2];
            [enc setBuffer:d.relBuf offset:0 atIndex:3];
            [enc setBuffer:d.qkvProjBuf offset:0 atIndex:4];
            [enc setBuffer:d.attnGatedBuf offset:0 atIndex:5];
            [enc setBytes:&adp length:sizeof(adp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    });

    ms_router = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        RouterParams rp{1, H, d.cfg.n_routed_experts, d.cfg.num_experts_per_tok, d.cfg.route_scale};
        for (uint32_t v = 0; v < 48; ++v) {
            const auto& lw = d.layers[d.cfg.schedule[v].first];
            [enc setComputePipelineState:d.pso_router_gemv];
            [enc setBuffer:d.normOutF32Buf offset:0 atIndex:0];
            [enc setBuffer:d.weightBuf offset:lw.router_weight.offset atIndex:1];
            [enc setBuffer:d.routerLogitsBuf offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(d.cfg.n_routed_experts / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:d.pso_router_select];
            [enc setBuffer:d.routerLogitsBuf offset:0 atIndex:0];
            [enc setBuffer:d.weightBuf offset:lw.router_bias.offset atIndex:1];
            [enc setBuffer:d.routerIndsBuf offset:0 atIndex:2];
            [enc setBuffer:d.routerWeightsBuf offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    });

    MoeParams moep{1, 0, d.cfg.mlp_gate_softcap, d.cfg.mlp_up_softcap, sconv_scale};
    const bool use_sb = (d.cfg.layout_version >= 2u && d.cfg.expert_bits == 3u);
    ms_moe_w13 = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (uint32_t v = 0; v < 48; ++v) {
            const auto& lw = d.layers[d.cfg.schedule[v].first];
            [enc setComputePipelineState:d.pso_moe_w13_t1];
            [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:0];
            if (use_sb) {
                [enc setBuffer:d.weightBuf offset:lw.w13_sb.offset atIndex:1];
                [enc setBuffer:d.routerIndsBuf offset:0 atIndex:2];
                [enc setBuffer:d.moeActBuf offset:0 atIndex:3];
                [enc setBytes:&moep length:sizeof(moep) atIndex:4];
            } else {
                [enc setBuffer:d.weightBuf offset:lw.w13.weight.offset atIndex:1];
                [enc setBuffer:d.weightBuf offset:lw.w13.scales.offset atIndex:2];
                [enc setBuffer:d.weightBuf offset:lw.w13.biases.offset atIndex:3];
                [enc setBuffer:d.routerIndsBuf offset:0 atIndex:4];
                [enc setBuffer:d.moeActBuf offset:0 atIndex:5];
                [enc setBytes:&moep length:sizeof(moep) atIndex:6];
            }
            [enc dispatchThreadgroups:MTLSizeMake((d.cfg.expert_bits == 2u) ? 144u : 72u, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    });

    ms_moe_w2 = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        for (uint32_t v = 0; v < 48; ++v) {
            const auto& lw = d.layers[d.cfg.schedule[v].first];
            const auto& vs = d.visits[v];
            [enc setComputePipelineState:d.pso_moe_w2_conv_t1];
            [enc setBuffer:d.moeActBuf offset:0 atIndex:0];
            if (use_sb) {
                [enc setBuffer:d.weightBuf offset:lw.w2_sb.offset atIndex:1];
                [enc setBuffer:d.routerIndsBuf offset:0 atIndex:2];
                [enc setBuffer:d.routerWeightsBuf offset:0 atIndex:3];
                [enc setBuffer:d.weightBuf offset:lw.mlp_conv.offset atIndex:4];
                [enc setBuffer:vs.conv_buf offset:vs.off_mlp atIndex:5];
                [enc setBuffer:d.residualBuf offset:0 atIndex:6];
                [enc setBuffer:d.hNextBuf offset:0 atIndex:7];
                [enc setBytes:&moep length:sizeof(moep) atIndex:8];
            } else {
                [enc setBuffer:d.weightBuf offset:lw.w2.weight.offset atIndex:1];
                [enc setBuffer:d.weightBuf offset:lw.w2.scales.offset atIndex:2];
                [enc setBuffer:d.weightBuf offset:lw.w2.biases.offset atIndex:3];
                [enc setBuffer:d.routerIndsBuf offset:0 atIndex:4];
                [enc setBuffer:d.routerWeightsBuf offset:0 atIndex:5];
                [enc setBuffer:d.weightBuf offset:lw.mlp_conv.offset atIndex:6];
                [enc setBuffer:vs.conv_buf offset:vs.off_mlp atIndex:7];
                [enc setBuffer:d.residualBuf offset:0 atIndex:8];
                [enc setBuffer:d.hNextBuf offset:0 atIndex:9];
                [enc setBytes:&moep length:sizeof(moep) atIndex:10];
            }
            [enc dispatchThreadgroups:MTLSizeMake((d.cfg.expert_bits == 2u) ? 288u : 144u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    });

    ms_lm_head = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        LmHeadParams lmp{1, H, d.cfg.unpadded_vocab_size, d.cfg.head_bits, (H * d.cfg.head_bits) / 32u,
                         H / d.cfg.group_size, d.cfg.final_logit_softcapping, 1};
        [enc setComputePipelineState:d.pso_lm_head];
        [enc setBuffer:d.finalHiddenBuf offset:0 atIndex:0];
        [enc setBuffer:d.weightBuf offset:d.lm_head_ref.weight.offset atIndex:1];
        [enc setBuffer:d.weightBuf offset:d.lm_head_ref.scales.offset atIndex:2];
        [enc setBuffer:d.weightBuf offset:d.lm_head_ref.biases.offset atIndex:3];
        [enc setBuffer:d.logitsBuf offset:0 atIndex:4];
        [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d.cfg.unpadded_vocab_size, 16u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });

    ms_argmax = time_cb([&](id<MTLComputeCommandEncoder> enc) {
        ArgmaxParams amp{1, d.cfg.unpadded_vocab_size};
        [enc setComputePipelineState:d.pso_argmax1];
        [enc setBuffer:d.logitsBuf offset:0 atIndex:0];
        [enc setBuffer:d.argmaxPartValBuf offset:0 atIndex:1];
        [enc setBuffer:d.argmaxPartIdxBuf offset:0 atIndex:2];
        [enc setBytes:&amp length:sizeof(amp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:d.pso_argmax2];
        [enc setBuffer:d.argmaxPartValBuf offset:0 atIndex:0];
        [enc setBuffer:d.argmaxPartIdxBuf offset:0 atIndex:1];
        [enc setBuffer:d.argmaxOutBuf offset:0 atIndex:2];
        [enc setBytes:&amp length:sizeof(amp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });

    double tot = ms_attn_res + ms_loop + ms_qproj + ms_oproj + ms_convs + ms_qkv_rel_attn + ms_router + ms_moe_w13 + ms_moe_w2 + ms_lm_head + ms_argmax;
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
        "\n=== Pure Metal 4 T=1 Per-Stage GPU Profile (48 visits + LM Head) ===\n"
        "  AttnRes (96x)     : %6.2f ms\n"
        "  Loop Ctrl (24x)   : %6.2f ms\n"
        "  Attn QKV Proj(48x): %6.2f ms\n"
        "  Attn O Proj (48x) : %6.2f ms\n"
        "  RelProj+Attn(48x) : %6.2f ms\n"
        "  Router (48x)      : %6.2f ms\n"
        "  MoE W13 3bit(48x) : %6.2f ms\n"
        "  MoE W2+Conv (48x) : %6.2f ms\n"
        "  LM Head 4bit      : %6.2f ms\n"
        "  GPU Argmax        : %6.2f ms\n"
        "  SUM               : %6.2f ms (%.1f tok/s ceiling)\n\n",
        ms_attn_res, ms_loop, ms_qproj, ms_oproj, ms_qkv_rel_attn,
        ms_router, ms_moe_w13, ms_moe_w2, ms_lm_head, ms_argmax,
        tot, 1000.0 / std::max(0.1, tot));
    (void)block_bytes; (void)dconv_scale;
    return std::string(buf);
}

void Inkling2NativeEngine::load_dflash2(const std::string& dflash_pack_path) {
    auto& d = *impl_;
    if (d.dfWeightBuf) {
        d.dfWeightBuf = nil;
        if (d.df_mmap_ptr && d.df_mmap_ptr != MAP_FAILED) munmap(d.df_mmap_ptr, d.df_mmap_len);
        if (d.df_fd >= 0) close(d.df_fd);
        d.df_mmap_ptr = nullptr;
        d.df_fd = -1;
    }

    d.df_fd = open(dflash_pack_path.c_str(), O_RDONLY);
    if (d.df_fd < 0) throw std::runtime_error("Failed to open DFlash2 pack: " + dflash_pack_path);
    struct stat st {};
    if (fstat(d.df_fd, &st) != 0) throw std::runtime_error("fstat failed on DFlash2 pack");
    d.df_mmap_len = static_cast<size_t>(st.st_size);

    uint8_t hdr[24];
    if (pread(d.df_fd, hdr, 24, 0) != 24) throw std::runtime_error("Failed to read DFlash2 header");
    if (std::memcmp(hdr, "CSPDF2V1", 8) != 0) throw std::runtime_error("Invalid DFlash2 pack magic");
    uint32_t ver = 0, jlen = 0;
    uint64_t fsz = 0;
    std::memcpy(&ver, hdr + 8, 4);
    std::memcpy(&jlen, hdr + 12, 4);
    std::memcpy(&fsz, hdr + 16, 8);
    if (ver != 1 || fsz != d.df_mmap_len) throw std::runtime_error("Invalid DFlash2 pack version/size");

    std::string jstr(jlen, '\0');
    if (pread(d.df_fd, jstr.data(), jlen, 24) != static_cast<ssize_t>(jlen)) {
        throw std::runtime_error("Failed to read DFlash2 JSON manifest");
    }
    NSData* data = [NSData dataWithBytes:jstr.data() length:jstr.size()];
    NSError* err = nil;
    NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
    if (!root || err) throw std::runtime_error("Failed to parse DFlash2 manifest JSON");

    NSDictionary* c = root[@"config"];
    d.df_num_layers = [c[@"num_hidden_layers"] unsignedIntValue];
    d.df_inter      = [c[@"intermediate_size"] unsignedIntValue];
    d.df_n_heads    = [c[@"num_attention_heads"] unsignedIntValue];
    d.df_n_kv       = [c[@"num_key_value_heads"] unsignedIntValue];
    d.df_head_dim   = [c[@"head_dim"] unsignedIntValue];
    d.df_window     = [c[@"sliding_window"] unsignedIntValue];
    d.df_bits       = [c[@"bits"] unsignedIntValue];
    d.df_gs         = [c[@"group_size"] unsignedIntValue];
    d.df_conv_gs    = [c[@"conv_group_size"] unsignedIntValue];
    d.df_conv_ks    = [c[@"conv_kernel_size"] unsignedIntValue];
    d.df_mask_id    = [c[@"mask_token_id"] unsignedIntValue];
    d.df_sel_rank   = [c[@"selector_rank"] unsignedIntValue];
    d.df_eps        = [c[@"rms_norm_eps"] floatValue];
    d.df_rope_theta = [c[@"rope_theta"] floatValue];
    d.df_softcap    = [c[@"final_logit_softcapping"] floatValue];

    std::unordered_map<std::string, TensorSlice> dm;
    NSDictionary* tensors = root[@"tensors"];
    for (NSString* k in tensors) {
        NSDictionary* info = tensors[k];
        dm[[k UTF8String]] = TensorSlice{
            [info[@"offset"] unsignedLongLongValue],
            [info[@"nbytes"] unsignedLongLongValue],
        };
    }
    auto dreq = [&](const std::string& n) -> TensorSlice {
        auto it = dm.find(n);
        if (it == dm.end()) throw std::runtime_error("Missing DFlash2 tensor: " + n);
        return it->second;
    };
    auto dql = [&](const std::string& p) -> QLinearRef {
        return QLinearRef{dreq(p + ".weight"), dreq(p + ".scales"), dreq(p + ".biases")};
    };

    d.df_fc              = dql("fc");
    d.df_hidden_norm     = dreq("hidden_norm.weight");
    d.df_norm            = dreq("norm.weight");
    d.df_sel_hidden_proj = dql("selector.hidden_proj");
    d.df_sel_pred_cb     = dreq("selector.pred_cb");
    d.df_sel_succ_cb     = dreq("selector.succ_cb");

    d.df_layers.resize(d.df_num_layers);
    for (uint32_t li = 0; li < d.df_num_layers; ++li) {
        std::string p = "L" + std::to_string(li);
        auto& lw = d.df_layers[li];
        lw.input_ln       = dreq(p + ".input_layernorm");
        lw.post_attn_ln   = dreq(p + ".post_attention_layernorm");
        lw.attn_conv_base = dreq(p + ".attn_conv.base");
        lw.attn_conv_proj = dql(p + ".attn_conv.proj");
        lw.q_proj         = dql(p + ".attn.q_proj");
        lw.k_proj         = dql(p + ".attn.k_proj");
        lw.v_proj         = dql(p + ".attn.v_proj");
        lw.o_proj         = dql(p + ".attn.o_proj");
        lw.q_norm         = dreq(p + ".attn.q_norm");
        lw.k_norm         = dreq(p + ".attn.k_norm");
        lw.mlp_conv_base  = dreq(p + ".mlp_conv.base");
        lw.mlp_conv_proj  = dql(p + ".mlp_conv.proj");
        lw.gate_proj      = dql(p + ".mlp.gate_proj");
        lw.up_proj        = dql(p + ".mlp.up_proj");
        lw.down_proj      = dql(p + ".mlp.down_proj");
    }

    d.df_mmap_ptr = mmap(nullptr, d.df_mmap_len, PROT_READ, MAP_SHARED, d.df_fd, 0);
    if (d.df_mmap_ptr == MAP_FAILED) throw std::runtime_error("mmap failed on DFlash2 pack");
    madvise(d.df_mmap_ptr, d.df_mmap_len, MADV_WILLNEED);
    d.dfWeightBuf = [d.device newBufferWithBytesNoCopy:d.df_mmap_ptr
                                                length:d.df_mmap_len
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
    if (!d.dfWeightBuf) throw std::runtime_error("newBufferWithBytesNoCopy failed on DFlash2 pack");

    // Allocate 5-layer context rings (2048 slots x 8 KV heads x 128D fp16 = 4 MiB per K/V -> 40 MiB total!)
    const size_t H = d.cfg.hidden_size; // 2304
    const size_t C = d.max_T;           // up to 64 new context tokens per chunk
    const size_t B = 16;                // max draft block size
    d.df_ring_k.resize(d.df_num_layers);
    d.df_ring_v.resize(d.df_num_layers);
    const size_t ring_bytes = size_t(d.df_window) * d.df_n_kv * d.df_head_dim * 2;
    for (uint32_t li = 0; li < d.df_num_layers; ++li) {
        d.df_ring_k[li] = d.alloc_shared(ring_bytes);
        d.df_ring_v[li] = d.alloc_shared(ring_bytes);
    }

    d.dfCatBuf      = d.alloc_shared(C * 4 * H * 2);
    d.dfCtxBuf      = d.alloc_shared(C * H * 2);
    d.dfCtxNormBuf  = d.alloc_shared(C * H * 2);
    d.dfTokBuf      = d.alloc_shared(B * sizeof(int32_t));
    d.dfHEmbBuf     = d.alloc_shared(B * H * 2);
    d.dfHF32Buf     = d.alloc_shared(B * H * 4);
    d.dfXNormBuf    = d.alloc_shared(B * H * 2);
    d.dfDynBuf      = d.alloc_shared(B * 576 * 2);
    d.dfXConvBuf    = d.alloc_shared(B * H * 2);
    d.dfQBuf        = d.alloc_shared(B * d.df_n_heads * d.df_head_dim * 2);
    d.dfQRotBuf     = d.alloc_shared(B * d.df_n_heads * d.df_head_dim * 2);
    d.dfCtxKBuf     = d.alloc_shared(C * d.df_n_kv * d.df_head_dim * 2);
    d.dfCtxVBuf     = d.alloc_shared(C * d.df_n_kv * d.df_head_dim * 2);
    d.dfPropKBuf    = d.alloc_shared(B * d.df_n_kv * d.df_head_dim * 2);
    d.dfPropKRotBuf = d.alloc_shared(B * d.df_n_kv * d.df_head_dim * 2);
    d.dfPropVBuf    = d.alloc_shared(B * d.df_n_kv * d.df_head_dim * 2);
    d.dfAttnOutBuf  = d.alloc_shared(B * d.df_n_heads * d.df_head_dim * 2);
    d.dfOProjBuf    = d.alloc_shared(B * H * 2);
    d.dfGateBuf     = d.alloc_shared(B * d.df_inter * 2);
    d.dfUpBuf       = d.alloc_shared(B * d.df_inter * 2);
    d.dfActBuf      = d.alloc_shared(B * d.df_inter * 2);
    d.dfDownBuf     = d.alloc_shared(B * H * 2);
    d.dfDraftHidBuf = d.alloc_shared(B * H * 2);
    d.dfSelProjBuf  = d.alloc_shared(B * d.df_sel_rank * 2);
    d.dfBlkValsBuf  = d.alloc_shared(B * 256 * 16 * sizeof(float));
    d.dfBlkIdsBuf   = d.alloc_shared(B * 256 * 16 * sizeof(int32_t));
    d.dfDraftOutBuf = d.alloc_shared(B * sizeof(int32_t));

    d.df_ctx_pos = 0;
    d.df_loaded = true;
}

NativeBenchStats Inkling2NativeEngine::generate_speculative_greedy(
    const std::vector<int32_t>& prompt_tokens,
    uint32_t max_new_tokens,
    uint32_t verify_k,
    uint32_t draft_block,
    bool stop_on_eos
) {
    auto& d = *impl_;
    if (!d.df_loaded) {
        throw std::runtime_error("Call load_dflash2() before generate_speculative_greedy()");
    }
    if (verify_k < 1) verify_k = 1;
    if (draft_block < verify_k + 1) draft_block = verify_k + 1;
    if (draft_block > 8) draft_block = 8;

    reset();
    d.df_ctx_pos = 0;

    const uint32_t H = d.cfg.hidden_size; // 2304
    const float attn_scale = 1.0f / std::sqrt(float(d.df_head_dim));
    const uint32_t dq_df = d.df_n_heads * d.df_head_dim; // 4096
    const uint32_t dkv_df = d.df_n_kv * d.df_head_dim;   // 1024

    // Helper: ingest n_new captured rows (in d.captureBuf) into DFlash2 5-layer context rings
    auto df_ingest_only = [&](uint32_t n_new) {
        if (n_new == 0) return;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [d.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Concat [4, max_T, H] -> [n_new, 4*H]
            DfConcatParams cp{n_new, H, d.max_T * H};
            [enc setComputePipelineState:d.pso_df_concat];
            [enc setBuffer:d.captureBuf offset:0 atIndex:0];
            [enc setBuffer:d.dfCatBuf offset:0 atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_new * 4u * H, 256u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // fc: [n_new, 9216] -> [n_new, 2304]
            d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCatBuf, 0, d.df_fc, d.dfCtxBuf, 0,
                                 n_new, 4u * H, H, 0, H, 0, d.df_bits, d.df_gs);

            // hidden_norm -> dfCtxNormBuf
            DfNormParams np{n_new, H, 0, 0, d.df_eps};
            [enc setComputePipelineState:d.pso_df_rmsnorm];
            [enc setBuffer:d.dfCtxBuf offset:0 atIndex:0];
            [enc setBuffer:d.dfWeightBuf offset:d.df_hidden_norm.offset atIndex:1];
            [enc setBuffer:d.dfCtxNormBuf offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_new, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Project & store context K/V into all 5 layers' rings
            for (uint32_t li = 0; li < d.df_num_layers; ++li) {
                const auto& lw = d.df_layers[li];
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCtxNormBuf, 0, lw.k_proj, d.dfCtxKBuf, 0,
                                     n_new, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCtxNormBuf, 0, lw.v_proj, d.dfCtxVBuf, 0,
                                     n_new, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                DfRopeStoreParams rp{n_new, d.df_n_kv, d.df_ctx_pos, d.df_window, 2u, d.df_eps, d.df_rope_theta};
                [enc setComputePipelineState:d.pso_df_rope_store];
                [enc setBuffer:d.dfCtxKBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfCtxVBuf offset:0 atIndex:1];
                [enc setBuffer:d.dfWeightBuf offset:lw.k_norm.offset atIndex:2];
                [enc setBuffer:d.df_ring_k[li] offset:0 atIndex:3];
                [enc setBuffer:d.df_ring_v[li] offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(d.df_n_kv, n_new, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            d.df_ctx_pos += n_new;
        }
    };

    // Helper: ingest n_new context rows AND draft `draft_block - 1` tokens in ONE single MTLCommandBuffer!
    auto df_draft_step = [&](uint32_t n_new, int32_t anchor_tok, std::vector<int32_t>& out_drafts) -> double {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t L = draft_block;
        const uint32_t P = std::min(verify_k, L - 1u);

        // Fill [anchor, mask, ..., mask]
        int32_t* tptr = reinterpret_cast<int32_t*>(d.dfTokBuf.contents);
        tptr[0] = anchor_tok;
        for (uint32_t i = 1; i < L; ++i) tptr[i] = static_cast<int32_t>(d.df_mask_id);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [d.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // A. Project n_new newly committed target captures -> dfCtxNormBuf
            if (n_new > 0) {
                DfConcatParams cp{n_new, H, d.max_T * H};
                [enc setComputePipelineState:d.pso_df_concat];
                [enc setBuffer:d.captureBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfCatBuf offset:0 atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_new * 4u * H, 256u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCatBuf, 0, d.df_fc, d.dfCtxBuf, 0,
                                     n_new, 4u * H, H, 0, H, 0, d.df_bits, d.df_gs);

                DfNormParams np{n_new, H, 0, 0, d.df_eps};
                [enc setComputePipelineState:d.pso_df_rmsnorm];
                [enc setBuffer:d.dfCtxBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfWeightBuf offset:d.df_hidden_norm.offset atIndex:1];
                [enc setBuffer:d.dfCtxNormBuf offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_new, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            const uint32_t ctx_end = d.df_ctx_pos + n_new;

            // B. Embed [anchor, mask, ...] using Target's embed + embed_norm -> dfHEmbBuf -> FP32 dfHF32Buf!
            {
                EmbedParams ep{L, H, d.cfg.embed_bits, (H * d.cfg.embed_bits) / 32u,
                               H / d.cfg.group_size, d.cfg.rms_norm_eps};
                [enc setComputePipelineState:d.pso_embed];
                [enc setBuffer:d.dfTokBuf offset:0 atIndex:0];
                [enc setBuffer:d.weightBuf offset:d.embed_ref.weight.offset atIndex:1];
                [enc setBuffer:d.weightBuf offset:d.embed_ref.scales.offset atIndex:2];
                [enc setBuffer:d.weightBuf offset:d.embed_ref.biases.offset atIndex:3];
                [enc setBuffer:d.weightBuf offset:d.embed_norm_w.offset atIndex:4];
                [enc setBuffer:d.dfHEmbBuf offset:0 atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t n_el = L * H;
                [enc setComputePipelineState:d.pso_df_h2f];
                [enc setBuffer:d.dfHEmbBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfHF32Buf offset:0 atIndex:1];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_el, 256u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // C. Run all 5 DFlash2 layers!
            for (uint32_t li = 0; li < d.df_num_layers; ++li) {
                const auto& lw = d.df_layers[li];

                // 1. input_layernorm (f32 -> half)
                {
                    DfNormParams np{L, H, 1, 0, d.df_eps};
                    [enc setComputePipelineState:d.pso_df_rmsnorm];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:0];
                    [enc setBuffer:d.dfWeightBuf offset:lw.input_ln.offset atIndex:1];
                    [enc setBuffer:d.dfXNormBuf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2. attention_conv.prepare
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXNormBuf, 0, lw.attn_conv_proj, d.dfDynBuf, 0,
                                     L, H, 576, 0, 576, 0, d.df_bits, d.df_gs);
                {
                    DfConvParams cp{L, H, d.df_conv_gs, H / d.df_conv_gs, d.df_conv_ks, 0u};
                    [enc setComputePipelineState:d.pso_df_dyn_conv];
                    [enc setBuffer:d.dfXNormBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfDynBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.attn_conv_base.offset atIndex:2];
                    [enc setBuffer:d.dfXConvBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(L * H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 3. Context K/V update (if n_new > 0)
                if (n_new > 0) {
                    d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCtxNormBuf, 0, lw.k_proj, d.dfCtxKBuf, 0,
                                         n_new, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                    d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCtxNormBuf, 0, lw.v_proj, d.dfCtxVBuf, 0,
                                         n_new, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                    DfRopeStoreParams rp{n_new, d.df_n_kv, d.df_ctx_pos, d.df_window, 2u, d.df_eps, d.df_rope_theta};
                    [enc setComputePipelineState:d.pso_df_rope_store];
                    [enc setBuffer:d.dfCtxKBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfCtxVBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.k_norm.offset atIndex:2];
                    [enc setBuffer:d.df_ring_k[li] offset:0 atIndex:3];
                    [enc setBuffer:d.df_ring_v[li] offset:0 atIndex:4];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(d.df_n_kv, n_new, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 4. Proposal Q/K/V + Q/K Norm + RoPE at offset ctx_end
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.q_proj, d.dfQBuf, 0,
                                     L, H, dq_df, 0, dq_df, 0, d.df_bits, d.df_gs);
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.k_proj, d.dfPropKBuf, 0,
                                     L, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.v_proj, d.dfPropVBuf, 0,
                                     L, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);

                {
                    DfRopeStoreParams qrp{L, d.df_n_heads, ctx_end, d.df_window, 0u, d.df_eps, d.df_rope_theta};
                    [enc setComputePipelineState:d.pso_df_rope_store];
                    [enc setBuffer:d.dfQBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfPropVBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.q_norm.offset atIndex:2];
                    [enc setBuffer:d.dfQRotBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfPropVBuf offset:0 atIndex:4];
                    [enc setBytes:&qrp length:sizeof(qrp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(d.df_n_heads, L, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    DfRopeStoreParams krp{L, d.df_n_kv, ctx_end, d.df_window, 1u, d.df_eps, d.df_rope_theta};
                    [enc setBuffer:d.dfPropKBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfWeightBuf offset:lw.k_norm.offset atIndex:2];
                    [enc setBuffer:d.dfPropKRotBuf offset:0 atIndex:3];
                    [enc setBytes:&krp length:sizeof(krp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(d.df_n_kv, L, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 5. Non-causal sliding block attention over ring[..ctx_end-1] + prop[0..L-1]
                {
                    DfAttnParams ap{L, ctx_end, d.df_window, d.df_window - 1u, attn_scale};
                    [enc setComputePipelineState:d.pso_df_block_attn];
                    [enc setBuffer:d.dfQRotBuf offset:0 atIndex:0];
                    [enc setBuffer:d.df_ring_k[li] offset:0 atIndex:1];
                    [enc setBuffer:d.df_ring_v[li] offset:0 atIndex:2];
                    [enc setBuffer:d.dfPropKRotBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfPropVBuf offset:0 atIndex:4];
                    [enc setBuffer:d.dfAttnOutBuf offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(d.df_n_heads, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // 6. o_proj + attention_conv.finish + FP32 residual add!
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfAttnOutBuf, 0, lw.o_proj, d.dfOProjBuf, 0,
                                     L, dq_df, H, 0, H, 0, d.df_bits, d.df_gs);
                {
                    DfConvParams cp{L, H, d.df_conv_gs, H / d.df_conv_gs, d.df_conv_ks, 1u};
                    [enc setComputePipelineState:d.pso_df_dyn_conv];
                    [enc setBuffer:d.dfOProjBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfDynBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.attn_conv_base.offset atIndex:2];
                    [enc setBuffer:d.dfXConvBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(L * H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 7. post_attention_layernorm + mlp_conv.prepare
                {
                    DfNormParams np{L, H, 1, 0, d.df_eps};
                    [enc setComputePipelineState:d.pso_df_rmsnorm];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:0];
                    [enc setBuffer:d.dfWeightBuf offset:lw.post_attn_ln.offset atIndex:1];
                    [enc setBuffer:d.dfXNormBuf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXNormBuf, 0, lw.mlp_conv_proj, d.dfDynBuf, 0,
                                     L, H, 576, 0, 576, 0, d.df_bits, d.df_gs);
                {
                    DfConvParams cp{L, H, d.df_conv_gs, H / d.df_conv_gs, d.df_conv_ks, 0u};
                    [enc setComputePipelineState:d.pso_df_dyn_conv];
                    [enc setBuffer:d.dfXNormBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfDynBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.mlp_conv_base.offset atIndex:2];
                    [enc setBuffer:d.dfXConvBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(L * H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 8. Gated SwiGLU MLP + mlp_conv.finish + FP32 residual add!
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.gate_proj, d.dfGateBuf, 0,
                                     L, H, d.df_inter, 0, d.df_inter, 0, d.df_bits, d.df_gs);
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.up_proj, d.dfUpBuf, 0,
                                     L, H, d.df_inter, 0, d.df_inter, 0, d.df_bits, d.df_gs);
                {
                    uint32_t n_act = L * d.df_inter;
                    [enc setComputePipelineState:d.pso_df_silu_mul];
                    [enc setBuffer:d.dfGateBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfUpBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfActBuf offset:0 atIndex:2];
                    [enc setBytes:&n_act length:sizeof(n_act) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_act, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfActBuf, 0, lw.down_proj, d.dfDownBuf, 0,
                                     L, d.df_inter, H, 0, H, 0, d.df_bits, d.df_gs);
                {
                    DfConvParams cp{L, H, d.df_conv_gs, H / d.df_conv_gs, d.df_conv_ks, 1u};
                    [enc setComputePipelineState:d.pso_df_dyn_conv];
                    [enc setBuffer:d.dfDownBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfDynBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.mlp_conv_base.offset atIndex:2];
                    [enc setBuffer:d.dfXConvBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(L * H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            // D. Final Norm on positions [1 .. L-1] (P = L - 1 draft rows!) -> dfDraftHidBuf [P, H]
            {
                DfNormParams np{P, H, 1, 0, d.df_eps};
                [enc setComputePipelineState:d.pso_df_rmsnorm];
                [enc setBuffer:d.dfHF32Buf offset:size_t(H) * sizeof(float) atIndex:0]; // skip anchor row 0!
                [enc setBuffer:d.dfWeightBuf offset:d.df_norm.offset atIndex:1];
                [enc setBuffer:d.dfDraftHidBuf offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // E+F. FUSED Target LM Head + Per-Block Top-16 (zero 5.6 MiB logitsBuf round-trip!)
            //      + CandidateSelector hidden_projection [P, 256] + Sequential Pairwise Scoring!
            d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfDraftHidBuf, 0, d.df_sel_hidden_proj, d.dfSelProjBuf, 0,
                                 P, H, d.df_sel_rank, 0, d.df_sel_rank, 0, 8u, d.df_gs);
            {
                LmHeadParams lmp{P, H, d.cfg.unpadded_vocab_size, d.cfg.head_bits,
                                 (H * d.cfg.head_bits) / 32u, H / d.cfg.group_size, 0.0f, 0u};
                const bool use_fused_topk = (d.cfg.head_bits == 4u && P >= 2);
                DfSelectParams sp{P, d.cfg.unpadded_vocab_size, d.df_sel_rank, anchor_tok, d.df_softcap,
                                  use_fused_topk ? 256u : 64u};
                if (use_fused_topk) {
                    [enc setComputePipelineState:d.pso_lm_head_q4_topk16];
                    [enc setBuffer:d.dfDraftHidBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.weight.offset atIndex:1];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.scales.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.biases.offset atIndex:3];
                    [enc setBuffer:d.dfBlkValsBuf offset:0 atIndex:4];
                    [enc setBuffer:d.dfBlkIdsBuf offset:0 atIndex:5];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:d.pso_lm_head_batched];
                    [enc setBuffer:d.dfDraftHidBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.weight.offset atIndex:1];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.scales.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.biases.offset atIndex:3];
                    [enc setBuffer:d.logitsBuf offset:0 atIndex:4];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d.cfg.unpadded_vocab_size, 16u), ceil_div(P, 8u), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:d.pso_df_topk1];
                    [enc setBuffer:d.logitsBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfBlkValsBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfBlkIdsBuf offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64, P, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                [enc setComputePipelineState:d.pso_df_topk2_sel];
                [enc setBuffer:d.dfBlkValsBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfBlkIdsBuf offset:0 atIndex:1];
                [enc setBuffer:d.dfSelProjBuf offset:0 atIndex:2];
                [enc setBuffer:d.dfWeightBuf offset:d.df_sel_pred_cb.offset atIndex:3];
                [enc setBuffer:d.dfWeightBuf offset:d.df_sel_succ_cb.offset atIndex:4];
                [enc setBuffer:d.dfDraftOutBuf offset:0 atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error != nil) {
                throw std::runtime_error(std::string("DFlash2 Metal error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            d.df_ctx_pos = ctx_end;
        }

        const int32_t* out_ids = reinterpret_cast<const int32_t*>(d.dfDraftOutBuf.contents);
        out_drafts.assign(out_ids, out_ids + std::min(verify_k, P));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    // Exact conv-history rollback helper after partial verify acceptance (n_acc < T)
    auto rollback_verify = [&](uint32_t pos_before, uint32_t n_acc) {
        d.cur_pos = pos_before + n_acc;
        const size_t k_row_bytes = 1024 * sizeof(float);
        const size_t h_row_bytes = H * sizeof(float);
        for (auto& vs : d.visits) {
            const uint8_t* hbase = static_cast<const uint8_t*>(vs.hist_buf.contents);
            uint8_t* cbase = static_cast<uint8_t*>(vs.conv_buf.contents);
            std::memcpy(cbase + vs.off_k,    hbase + vs.hoff_k    + size_t(n_acc) * k_row_bytes, 3 * k_row_bytes);
            std::memcpy(cbase + vs.off_v,    hbase + vs.hoff_v    + size_t(n_acc) * k_row_bytes, 3 * k_row_bytes);
            std::memcpy(cbase + vs.off_attn, hbase + vs.hoff_attn + size_t(n_acc) * h_row_bytes, 3 * h_row_bytes);
            std::memcpy(cbase + vs.off_mlp,  hbase + vs.hoff_mlp  + size_t(n_acc) * h_row_bytes, 3 * h_row_bytes);
        }
    };

    NativeBenchStats res;
    res.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    res.output_tokens.reserve(max_new_tokens);

    // 1. Prefill prompt chunks (capturing features for DFlash2 context!)
    const auto t_pre0 = std::chrono::steady_clock::now();
    int32_t anchor = 0;
    size_t offset = 0;
    uint32_t pending_ctx = 0;
    while (offset < prompt_tokens.size()) {
        uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(d.max_T, prompt_tokens.size() - offset));
        bool is_last = (offset + chunk == prompt_tokens.size());
        auto st = d.run_forward_chunk(prompt_tokens.data() + offset, chunk, false, is_last, true, false);
        if (!is_last) {
            df_ingest_only(chunk);
        } else {
            anchor = st.next_token;
            pending_ctx = chunk;
        }
        offset += chunk;
    }
    const auto t_pre1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    res.prefill_tps = res.prompt_tokens / (res.prefill_ms / 1000.0);
    res.output_tokens.push_back(anchor);

    // 2. Speculative Draft-Verify Loop (100% Pure Metal 4 C++20!)
    const auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<int32_t> drafts;
    std::vector<int32_t> verify_blk;
    verify_blk.reserve(verify_k + 1);
    double verify_gpu_sum = 0.0;

    while (res.output_tokens.size() < max_new_tokens) {
        if (stop_on_eos && anchor == static_cast<int32_t>(d.cfg.eos_token_id)) break;

        // Draft k tokens using DFlash2
        double d_ms = df_draft_step(pending_ctx, anchor, drafts);
        res.draft_ms_total += d_ms;

        // Verify [anchor, d_0, ..., d_{k-1}] in ONE target forward!
        uint32_t rem = max_new_tokens - static_cast<uint32_t>(res.output_tokens.size());
        uint32_t k_use = std::min<uint32_t>(static_cast<uint32_t>(drafts.size()), rem);
        if (k_use == 0) break;

        verify_blk.clear();
        verify_blk.push_back(anchor);
        for (uint32_t j = 0; j < k_use; ++j) verify_blk.push_back(drafts[j]);

        const uint32_t pos_before = d.cur_pos;
        const uint32_t T_ver = static_cast<uint32_t>(verify_blk.size());
        auto vst = d.run_forward_chunk(verify_blk.data(), T_ver, true, true, true, true);
        res.verify_ms_total += vst.wall_ms;
        verify_gpu_sum += vst.gpu_ms;
        res.verify_steps += 1;
        res.total_drafted += k_use;

        const int32_t* target_preds = reinterpret_cast<const int32_t*>(d.argmaxOutBuf.contents);
        uint32_t n_match = 0;
        while (n_match < k_use && target_preds[n_match] == drafts[n_match]) {
            ++n_match;
        }
        res.total_accepted += n_match;

        // Emit matched drafts + the target's bonus/correction token!
        bool hit_eos = false;
        for (uint32_t j = 0; j < n_match && res.output_tokens.size() < max_new_tokens; ++j) {
            res.output_tokens.push_back(drafts[j]);
            if (stop_on_eos && drafts[j] == static_cast<int32_t>(d.cfg.eos_token_id)) {
                hit_eos = true;
                break;
            }
        }
        int32_t bonus_tok = target_preds[n_match];
        if (!hit_eos && res.output_tokens.size() < max_new_tokens) {
            res.output_tokens.push_back(bonus_tok);
            if (stop_on_eos && bonus_tok == static_cast<int32_t>(d.cfg.eos_token_id)) {
                hit_eos = true;
            }
        }

        const uint32_t n_acc = n_match + 1u; // anchor + n_match matched drafts committed into KV!
        if (n_acc < T_ver) {
            rollback_verify(pos_before, n_acc);
        }
        pending_ctx = n_acc; // next DFlash2 step ingests first n_acc rows of d.captureBuf!
        anchor = bonus_tok;
        if (hit_eos) break;
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    res.generated_tokens = static_cast<uint32_t>(res.output_tokens.size());
    res.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    uint32_t dec_toks = (res.generated_tokens > 1) ? (res.generated_tokens - 1) : 0;
    res.decode_tps = (dec_toks > 0) ? (dec_toks / (res.decode_ms / 1000.0)) : 0.0;
    res.avg_gpu_ms = (res.verify_steps > 0) ? (verify_gpu_sum / res.verify_steps) : 0.0;
    res.mean_tokens_per_step = (res.verify_steps > 0) ? (double(dec_toks) / res.verify_steps) : 1.0;
    res.acceptance_rate = (res.total_drafted > 0) ? (100.0 * res.total_accepted / res.total_drafted) : 0.0;
    return res;
}

bool Inkling2NativeEngine::has_dflash2() const { return impl_->df_loaded; }

NativeBenchStats Inkling2NativeEngine::generate_stream(
    const std::vector<int32_t>& prompt_tokens,
    const GenerateOptions& opts,
    std::function<bool(int32_t)> on_token
) {
    auto& d = *impl_;
    if (prompt_tokens.empty()) return {};

    auto is_stop_tok = [&](int32_t tok) -> bool {
        if (opts.stop_on_eos && tok == static_cast<int32_t>(d.cfg.eos_token_id)) return true;
        for (int32_t s : opts.stop_tokens) {
            if (tok == s) return true;
        }
        return false;
    };

    // Fast host sampler on logitsBuf[t_idx] when temperature > 0 (greedy uses GPU argmax!)
    std::mt19937_64 rng(opts.seed ? opts.seed
                                  : static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    auto sample_from_logits = [&](uint32_t t_idx) -> int32_t {
        if (opts.temperature <= 0.0f) {
            return reinterpret_cast<const int32_t*>(d.argmaxOutBuf.contents)[t_idx];
        }
        const uint32_t V = d.cfg.unpadded_vocab_size;
        const float* lg = reinterpret_cast<const float*>(d.logitsBuf.contents) + size_t(t_idx) * V;
        const float inv_t = 1.0f / std::max(1e-5f, opts.temperature);

        // Find max logit
        float max_l = -1e30f;
        for (uint32_t i = 0; i < V; ++i) {
            if (lg[i] > max_l) max_l = lg[i];
        }
        const float min_keep_l = (opts.min_p > 0.0f) ? (max_l + std::log(opts.min_p) / inv_t) : -1e30f;
        // Collect candidates within top_k (or > min_p / reasonable tail cutoff: max_l - 20/inv_t)
        const float floor_l = std::max(min_keep_l, max_l - 18.0f / inv_t);
        std::vector<std::pair<float, int32_t>> cands;
        cands.reserve(256);
        for (uint32_t i = 0; i < V; ++i) {
            if (lg[i] >= floor_l) {
                cands.emplace_back(lg[i], static_cast<int32_t>(i));
            }
        }
        if (cands.empty()) {
            return reinterpret_cast<const int32_t*>(d.argmaxOutBuf.contents)[t_idx];
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (opts.top_k > 0 && cands.size() > opts.top_k) {
            cands.resize(opts.top_k);
        }
        double sum_p = 0.0;
        std::vector<double> probs(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            probs[i] = std::exp(double(cands[i].first - max_l) * double(inv_t));
            sum_p += probs[i];
        }
        if (opts.top_p > 0.0f && opts.top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cands.size();
            for (size_t i = 0; i < cands.size(); ++i) {
                cum += probs[i] / sum_p;
                if (cum >= double(opts.top_p)) { cut = i + 1; break; }
            }
            cands.resize(std::max<size_t>(1, cut));
            probs.resize(cands.size());
            sum_p = std::accumulate(probs.begin(), probs.end(), 0.0);
        }
        std::uniform_real_distribution<double> dist(0.0, sum_p);
        double r = dist(rng);
        double acc = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            acc += probs[i];
            if (acc >= r) return cands[i].second;
        }
        return cands.back().second;
    };

    const bool can_spec = (opts.temperature <= 0.0f) &&
                          ((opts.use_dflash2 && d.df_loaded) || opts.use_ngram);
    const bool use_df = can_spec && opts.use_dflash2 && d.df_loaded;
    const uint32_t verify_k = std::max(1u, std::min(opts.verify_k, 7u));
    const uint32_t draft_block = std::max(verify_k + 1u, std::min(opts.draft_block, 8u));
    const uint32_t H = d.cfg.hidden_size;
    const float attn_scale = 1.0f / std::sqrt(float(d.df_head_dim));
    const uint32_t dq_df = d.df_n_heads * d.df_head_dim;
    const uint32_t dkv_df = d.df_n_kv * d.df_head_dim;

    // Exact multi-turn prefix cache reuse check!
    // Level 1: Exact full-sequence extension (100% of prior prompt + prior reply reused).
    // Level 2: Prompt BoundarySnapshot rollback (reuses prior prompt even when chat template strips thinking!).
    uint32_t reused = 0;
    if (opts.reuse_prefix_cache && !d.cached_tokens.empty() &&
        d.cached_tokens.size() == d.cur_pos &&
        (!use_df || d.df_ctx_pos == d.cur_pos)) {
        if (prompt_tokens.size() > d.cached_tokens.size()) {
            bool match = true;
            for (size_t i = 0; i < d.cached_tokens.size(); ++i) {
                if (prompt_tokens[i] != d.cached_tokens[i]) { match = false; break; }
            }
            if (match) {
                reused = static_cast<uint32_t>(d.cached_tokens.size());
            }
        }
        if (reused == 0 && d.boundary_snap_pos > 0 &&
            d.boundary_snap_pos <= d.cached_tokens.size() &&
            prompt_tokens.size() > d.boundary_snap_pos &&
            (d.cur_pos - d.boundary_snap_pos) < 1024u &&
            (!use_df || (d.df_ctx_pos >= d.boundary_snap_pos &&
                         (d.df_ctx_pos - d.boundary_snap_pos) < d.df_window)) &&
            d.boundary_conv_snaps.size() == d.visits.size()) {
            bool match = true;
            for (uint32_t i = 0; i < d.boundary_snap_pos; ++i) {
                if (prompt_tokens[i] != d.cached_tokens[i]) { match = false; break; }
            }
            if (match) {
                for (size_t v = 0; v < d.visits.size(); ++v) {
                    std::memcpy(d.visits[v].conv_buf.contents,
                                d.boundary_conv_snaps[v].data(),
                                d.visits[v].total_conv_bytes);
                }
                d.cur_pos = d.boundary_snap_pos;
                d.df_ctx_pos = d.boundary_snap_pos;
                d.cached_tokens.resize(d.boundary_snap_pos);
                reused = d.boundary_snap_pos;
            }
        }
    }
    if (reused == 0) {
        reset();
    }

    // DFlash2 helpers (identical to generate_speculative_greedy, only run when use_df=true)
    auto df_ingest_only = [&](uint32_t n_new) {
        if (!use_df || n_new == 0) return;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [d.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            DfConcatParams cp{n_new, H, d.max_T * H};
            [enc setComputePipelineState:d.pso_df_concat];
            [enc setBuffer:d.captureBuf offset:0 atIndex:0];
            [enc setBuffer:d.dfCatBuf offset:0 atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_new * 4u * H, 256u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCatBuf, 0, d.df_fc, d.dfCtxBuf, 0,
                                 n_new, 4u * H, H, 0, H, 0, d.df_bits, d.df_gs);

            DfNormParams np{n_new, H, 0, 0, d.df_eps};
            [enc setComputePipelineState:d.pso_df_rmsnorm];
            [enc setBuffer:d.dfCtxBuf offset:0 atIndex:0];
            [enc setBuffer:d.dfWeightBuf offset:d.df_hidden_norm.offset atIndex:1];
            [enc setBuffer:d.dfCtxNormBuf offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_new, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (uint32_t li = 0; li < d.df_num_layers; ++li) {
                const auto& lw = d.df_layers[li];
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCtxNormBuf, 0, lw.k_proj, d.dfCtxKBuf, 0,
                                     n_new, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCtxNormBuf, 0, lw.v_proj, d.dfCtxVBuf, 0,
                                     n_new, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                DfRopeStoreParams rp{n_new, d.df_n_kv, d.df_ctx_pos, d.df_window, 2u, d.df_eps, d.df_rope_theta};
                [enc setComputePipelineState:d.pso_df_rope_store];
                [enc setBuffer:d.dfCtxKBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfCtxVBuf offset:0 atIndex:1];
                [enc setBuffer:d.dfWeightBuf offset:lw.k_norm.offset atIndex:2];
                [enc setBuffer:d.df_ring_k[li] offset:0 atIndex:3];
                [enc setBuffer:d.df_ring_v[li] offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(d.df_n_kv, n_new, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            d.df_ctx_pos += n_new;
        }
    };

    id<MTLCommandBuffer> pending_cb = nil;
    uint32_t pending_ctx_end = 0;
    auto df_draft_step = [&](uint32_t n_new, int32_t anchor_tok, std::vector<int32_t>& out_drafts, bool wait_now = true) -> double {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t L = draft_block;
        const uint32_t P = std::min(verify_k, L - 1u);
        int32_t* tptr = reinterpret_cast<int32_t*>(d.dfTokBuf.contents);
        tptr[0] = anchor_tok;
        for (uint32_t i = 1; i < L; ++i) tptr[i] = static_cast<int32_t>(d.df_mask_id);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [d.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            if (n_new > 0) {
                DfConcatParams cp{n_new, H, d.max_T * H};
                [enc setComputePipelineState:d.pso_df_concat];
                [enc setBuffer:d.captureBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfCatBuf offset:0 atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_new * 4u * H, 256u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCatBuf, 0, d.df_fc, d.dfCtxBuf, 0,
                                     n_new, 4u * H, H, 0, H, 0, d.df_bits, d.df_gs);
                DfNormParams np{n_new, H, 0, 0, d.df_eps};
                [enc setComputePipelineState:d.pso_df_rmsnorm];
                [enc setBuffer:d.dfCtxBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfWeightBuf offset:d.df_hidden_norm.offset atIndex:1];
                [enc setBuffer:d.dfCtxNormBuf offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_new, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            const uint32_t ctx_end = d.df_ctx_pos + n_new;

            {
                EmbedParams ep{L, H, d.cfg.embed_bits, (H * d.cfg.embed_bits) / 32u,
                               H / d.cfg.group_size, d.cfg.rms_norm_eps};
                [enc setComputePipelineState:d.pso_embed];
                [enc setBuffer:d.dfTokBuf offset:0 atIndex:0];
                [enc setBuffer:d.weightBuf offset:d.embed_ref.weight.offset atIndex:1];
                [enc setBuffer:d.weightBuf offset:d.embed_ref.scales.offset atIndex:2];
                [enc setBuffer:d.weightBuf offset:d.embed_ref.biases.offset atIndex:3];
                [enc setBuffer:d.weightBuf offset:d.embed_norm_w.offset atIndex:4];
                [enc setBuffer:d.dfHEmbBuf offset:0 atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t n_el = L * H;
                [enc setComputePipelineState:d.pso_df_h2f];
                [enc setBuffer:d.dfHEmbBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfHF32Buf offset:0 atIndex:1];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_el, 256u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            for (uint32_t li = 0; li < d.df_num_layers; ++li) {
                const auto& lw = d.df_layers[li];
                {
                    DfNormParams np{L, H, 1, 0, d.df_eps};
                    [enc setComputePipelineState:d.pso_df_rmsnorm];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:0];
                    [enc setBuffer:d.dfWeightBuf offset:lw.input_ln.offset atIndex:1];
                    [enc setBuffer:d.dfXNormBuf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXNormBuf, 0, lw.attn_conv_proj, d.dfDynBuf, 0,
                                     L, H, 576, 0, 576, 0, d.df_bits, d.df_gs);
                {
                    DfConvParams cp{L, H, d.df_conv_gs, H / d.df_conv_gs, d.df_conv_ks, 0u};
                    [enc setComputePipelineState:d.pso_df_dyn_conv];
                    [enc setBuffer:d.dfXNormBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfDynBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.attn_conv_base.offset atIndex:2];
                    [enc setBuffer:d.dfXConvBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(L * H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (n_new > 0) {
                    d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCtxNormBuf, 0, lw.k_proj, d.dfCtxKBuf, 0,
                                         n_new, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                    d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfCtxNormBuf, 0, lw.v_proj, d.dfCtxVBuf, 0,
                                         n_new, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                    DfRopeStoreParams rp{n_new, d.df_n_kv, d.df_ctx_pos, d.df_window, 2u, d.df_eps, d.df_rope_theta};
                    [enc setComputePipelineState:d.pso_df_rope_store];
                    [enc setBuffer:d.dfCtxKBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfCtxVBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.k_norm.offset atIndex:2];
                    [enc setBuffer:d.df_ring_k[li] offset:0 atIndex:3];
                    [enc setBuffer:d.df_ring_v[li] offset:0 atIndex:4];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(d.df_n_kv, n_new, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.q_proj, d.dfQBuf, 0,
                                     L, H, dq_df, 0, dq_df, 0, d.df_bits, d.df_gs);
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.k_proj, d.dfPropKBuf, 0,
                                     L, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.v_proj, d.dfPropVBuf, 0,
                                     L, H, dkv_df, 0, dkv_df, 0, d.df_bits, d.df_gs);
                {
                    DfRopeStoreParams qrp{L, d.df_n_heads, ctx_end, d.df_window, 0u, d.df_eps, d.df_rope_theta};
                    [enc setComputePipelineState:d.pso_df_rope_store];
                    [enc setBuffer:d.dfQBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfPropVBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.q_norm.offset atIndex:2];
                    [enc setBuffer:d.dfQRotBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfPropVBuf offset:0 atIndex:4];
                    [enc setBytes:&qrp length:sizeof(qrp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(d.df_n_heads, L, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    DfRopeStoreParams krp{L, d.df_n_kv, ctx_end, d.df_window, 1u, d.df_eps, d.df_rope_theta};
                    [enc setBuffer:d.dfPropKBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfWeightBuf offset:lw.k_norm.offset atIndex:2];
                    [enc setBuffer:d.dfPropKRotBuf offset:0 atIndex:3];
                    [enc setBytes:&krp length:sizeof(krp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(d.df_n_kv, L, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                {
                    DfAttnParams ap{L, ctx_end, d.df_window, d.df_window - 1u, attn_scale};
                    [enc setComputePipelineState:d.pso_df_block_attn];
                    [enc setBuffer:d.dfQRotBuf offset:0 atIndex:0];
                    [enc setBuffer:d.df_ring_k[li] offset:0 atIndex:1];
                    [enc setBuffer:d.df_ring_v[li] offset:0 atIndex:2];
                    [enc setBuffer:d.dfPropKRotBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfPropVBuf offset:0 atIndex:4];
                    [enc setBuffer:d.dfAttnOutBuf offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(d.df_n_heads, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfAttnOutBuf, 0, lw.o_proj, d.dfOProjBuf, 0,
                                     L, dq_df, H, 0, H, 0, d.df_bits, d.df_gs);
                {
                    DfConvParams cp{L, H, d.df_conv_gs, H / d.df_conv_gs, d.df_conv_ks, 1u};
                    [enc setComputePipelineState:d.pso_df_dyn_conv];
                    [enc setBuffer:d.dfOProjBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfDynBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.attn_conv_base.offset atIndex:2];
                    [enc setBuffer:d.dfXConvBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(L * H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    DfNormParams np{L, H, 1, 0, d.df_eps};
                    [enc setComputePipelineState:d.pso_df_rmsnorm];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:0];
                    [enc setBuffer:d.dfWeightBuf offset:lw.post_attn_ln.offset atIndex:1];
                    [enc setBuffer:d.dfXNormBuf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXNormBuf, 0, lw.mlp_conv_proj, d.dfDynBuf, 0,
                                     L, H, 576, 0, 576, 0, d.df_bits, d.df_gs);
                {
                    DfConvParams cp{L, H, d.df_conv_gs, H / d.df_conv_gs, d.df_conv_ks, 0u};
                    [enc setComputePipelineState:d.pso_df_dyn_conv];
                    [enc setBuffer:d.dfXNormBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfDynBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.mlp_conv_base.offset atIndex:2];
                    [enc setBuffer:d.dfXConvBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(L * H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.gate_proj, d.dfGateBuf, 0,
                                     L, H, d.df_inter, 0, d.df_inter, 0, d.df_bits, d.df_gs);
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfXConvBuf, 0, lw.up_proj, d.dfUpBuf, 0,
                                     L, H, d.df_inter, 0, d.df_inter, 0, d.df_bits, d.df_gs);
                {
                    uint32_t n_act = L * d.df_inter;
                    [enc setComputePipelineState:d.pso_df_silu_mul];
                    [enc setBuffer:d.dfGateBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfUpBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfActBuf offset:0 atIndex:2];
                    [enc setBytes:&n_act length:sizeof(n_act) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_act, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfActBuf, 0, lw.down_proj, d.dfDownBuf, 0,
                                     L, d.df_inter, H, 0, H, 0, d.df_bits, d.df_gs);
                {
                    DfConvParams cp{L, H, d.df_conv_gs, H / d.df_conv_gs, d.df_conv_ks, 1u};
                    [enc setComputePipelineState:d.pso_df_dyn_conv];
                    [enc setBuffer:d.dfDownBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfDynBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfWeightBuf offset:lw.mlp_conv_base.offset atIndex:2];
                    [enc setBuffer:d.dfXConvBuf offset:0 atIndex:3];
                    [enc setBuffer:d.dfHF32Buf offset:0 atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(L * H, 256u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            {
                DfNormParams np{P, H, 1, 0, d.df_eps};
                [enc setComputePipelineState:d.pso_df_rmsnorm];
                [enc setBuffer:d.dfHF32Buf offset:size_t(H) * sizeof(float) atIndex:0];
                [enc setBuffer:d.dfWeightBuf offset:d.df_norm.offset atIndex:1];
                [enc setBuffer:d.dfDraftHidBuf offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // Fused LM Head + Top-16 (zero 5.6 MiB logitsBuf round-trip!) + CandidateSelector!
            d.encode_qlinear_buf(enc, d.dfWeightBuf, d.dfDraftHidBuf, 0, d.df_sel_hidden_proj, d.dfSelProjBuf, 0,
                                 P, H, d.df_sel_rank, 0, d.df_sel_rank, 0, 8u, d.df_gs);
            {
                LmHeadParams lmp{P, H, d.cfg.unpadded_vocab_size, d.cfg.head_bits,
                                 (H * d.cfg.head_bits) / 32u, H / d.cfg.group_size, 0.0f, 0u};
                const bool use_fused_topk = (d.cfg.head_bits == 4u && P >= 2);
                DfSelectParams sp{P, d.cfg.unpadded_vocab_size, d.df_sel_rank, anchor_tok, d.df_softcap,
                                  use_fused_topk ? 256u : 64u};
                if (use_fused_topk) {
                    [enc setComputePipelineState:d.pso_lm_head_q4_topk16];
                    [enc setBuffer:d.dfDraftHidBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.weight.offset atIndex:1];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.scales.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.biases.offset atIndex:3];
                    [enc setBuffer:d.dfBlkValsBuf offset:0 atIndex:4];
                    [enc setBuffer:d.dfBlkIdsBuf offset:0 atIndex:5];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:d.pso_lm_head_batched];
                    [enc setBuffer:d.dfDraftHidBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.weight.offset atIndex:1];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.scales.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.biases.offset atIndex:3];
                    [enc setBuffer:d.logitsBuf offset:0 atIndex:4];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d.cfg.unpadded_vocab_size, 16u), ceil_div(P, 8u), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:d.pso_df_topk1];
                    [enc setBuffer:d.logitsBuf offset:0 atIndex:0];
                    [enc setBuffer:d.dfBlkValsBuf offset:0 atIndex:1];
                    [enc setBuffer:d.dfBlkIdsBuf offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64, P, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                [enc setComputePipelineState:d.pso_df_topk2_sel];
                [enc setBuffer:d.dfBlkValsBuf offset:0 atIndex:0];
                [enc setBuffer:d.dfBlkIdsBuf offset:0 atIndex:1];
                [enc setBuffer:d.dfSelProjBuf offset:0 atIndex:2];
                [enc setBuffer:d.dfWeightBuf offset:d.df_sel_pred_cb.offset atIndex:3];
                [enc setBuffer:d.dfWeightBuf offset:d.df_sel_succ_cb.offset atIndex:4];
                [enc setBuffer:d.dfDraftOutBuf offset:0 atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            if (wait_now) {
                [cb waitUntilCompleted];
                d.df_ctx_pos = ctx_end;
            } else {
                pending_cb = cb;
                pending_ctx_end = ctx_end;
            }
        }
        if (wait_now) {
            const int32_t* out_ids = reinterpret_cast<const int32_t*>(d.dfDraftOutBuf.contents);
            out_drafts.assign(out_ids, out_ids + std::min(verify_k, P));
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    auto rollback_verify = [&](uint32_t pos_before, uint32_t n_acc) {
        d.cur_pos = pos_before + n_acc;
        d.cached_tokens.resize(d.cur_pos);
        const size_t k_row_bytes = 1024 * sizeof(float);
        const size_t h_row_bytes = H * sizeof(float);
        for (auto& vs : d.visits) {
            const uint8_t* hbase = static_cast<const uint8_t*>(vs.hist_buf.contents);
            uint8_t* cbase = static_cast<uint8_t*>(vs.conv_buf.contents);
            std::memcpy(cbase + vs.off_k,    hbase + vs.hoff_k    + size_t(n_acc) * k_row_bytes, 3 * k_row_bytes);
            std::memcpy(cbase + vs.off_v,    hbase + vs.hoff_v    + size_t(n_acc) * k_row_bytes, 3 * k_row_bytes);
            std::memcpy(cbase + vs.off_attn, hbase + vs.hoff_attn + size_t(n_acc) * h_row_bytes, 3 * h_row_bytes);
            std::memcpy(cbase + vs.off_mlp,  hbase + vs.hoff_mlp  + size_t(n_acc) * h_row_bytes, 3 * h_row_bytes);
        }
    };

    // Basalt N-gram zero-compute prompt-lookup drafter (0.005 ms CPU scan!)
    std::vector<int32_t> history = prompt_tokens;
    auto try_ngram_draft = [&](uint32_t k, std::vector<int32_t>& out_drafts) -> bool {
        if (!opts.use_ngram || history.size() < 4) return false;
        // Try 4-gram first, then 3-gram over recent history (exclude the very last element which is anchor_tok)
        const size_t n = history.size();
        for (int gram : {4, 3}) {
            if (n < static_cast<size_t>(gram) + k) continue;
            // Match pattern ending with anchor_tok: history[n-gram .. n-1]
            // (note history.back() == anchor_tok!)
            for (size_t i = n - gram - 1; ; --i) {
                bool ok = true;
                for (int g = 0; g < gram; ++g) {
                    if (history[i + g] != history[n - gram + g]) { ok = false; break; }
                }
                if (ok && i + gram + k <= n - 1) {
                    out_drafts.assign(history.begin() + i + gram, history.begin() + i + gram + k);
                    return true;
                }
                if (i == 0) break;
            }
        }
        return false;
    };

    NativeBenchStats res;
    res.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    res.cached_prompt_tokens = reused;
    res.output_tokens.reserve(opts.max_new_tokens);

    // 1. Prefill ONLY the uncached tail tokens prompt_tokens[reused .. end]!
    const auto t_pre0 = std::chrono::steady_clock::now();
    int32_t anchor = 0;
    size_t offset = reused;
    uint32_t pending_ctx = 0;
    while (offset < prompt_tokens.size()) {
        uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(d.max_T, prompt_tokens.size() - offset));
        bool is_last = (offset + chunk == prompt_tokens.size());
        (void)d.run_forward_chunk(prompt_tokens.data() + offset, chunk, false, is_last, use_df, false);
        d.cached_tokens.insert(d.cached_tokens.end(),
                               prompt_tokens.begin() + offset,
                               prompt_tokens.begin() + offset + chunk);
        if (!is_last) {
            df_ingest_only(chunk);
        } else {
            anchor = sample_from_logits(0);
            pending_ctx = chunk;
        }
        offset += chunk;
    }
    // Save 3.5 MiB BoundarySnapshot at prompt boundary so multi-turn chats with stripped thinking still hit KV cache!
    d.boundary_conv_snaps.resize(d.visits.size());
    for (size_t v = 0; v < d.visits.size(); ++v) {
        d.boundary_conv_snaps[v].resize(d.visits[v].total_conv_bytes);
        std::memcpy(d.boundary_conv_snaps[v].data(),
                    d.visits[v].conv_buf.contents,
                    d.visits[v].total_conv_bytes);
    }
    d.boundary_snap_pos = d.cur_pos;
    const auto t_pre1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    uint32_t prefill_new = res.prompt_tokens - reused;
    res.prefill_tps = (res.prefill_ms > 0.0) ? (prefill_new / (res.prefill_ms / 1000.0)) : 0.0;

    if (opts.max_new_tokens == 0) return res;

    res.output_tokens.push_back(anchor);
    history.push_back(anchor);
    if (on_token && !on_token(anchor)) {
        res.generated_tokens = 1;
        return res;
    }
    if (is_stop_tok(anchor)) {
        res.generated_tokens = 1;
        return res;
    }

    // 2. Decode loop: Hybrid Basalt N-gram + Native DFlash2 OR Autoregressive T=1!
    const auto t_dec0 = std::chrono::steady_clock::now();
    double gpu_sum = 0.0;
    uint32_t steps_count = 0;
    std::vector<int32_t> drafts;
    std::vector<int32_t> verify_blk;
    verify_blk.reserve(verify_k + 1);

    if (can_spec) {
        std::vector<int32_t> emit_batch;
        emit_batch.reserve(verify_k + 2);
        std::chrono::steady_clock::time_point async_df_t0;
        while (res.output_tokens.size() < opts.max_new_tokens) {
            uint32_t rem = opts.max_new_tokens - static_cast<uint32_t>(res.output_tokens.size());
            uint32_t k_want = std::min(verify_k, rem);
            drafts.clear();

            if (pending_cb != nil) {
                // Collect asynchronously overlapping DFlash2 predraft launched during previous SSE stream!
                [pending_cb waitUntilCompleted];
                d.df_ctx_pos = pending_ctx_end;
                pending_cb = nil;
                const uint32_t P = std::min(verify_k, draft_block - 1u);
                const int32_t* out_ids = reinterpret_cast<const int32_t*>(d.dfDraftOutBuf.contents);
                drafts.assign(out_ids, out_ids + std::min(verify_k, P));
                res.draft_ms_total += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - async_df_t0).count();
            } else if (try_ngram_draft(k_want, drafts)) {
                res.ngram_hits += 1;
                if (use_df && pending_ctx > 0) {
                    df_ingest_only(pending_ctx);
                    pending_ctx = 0;
                }
            } else if (use_df) {
                double d_ms = df_draft_step(pending_ctx, anchor, drafts, true);
                res.draft_ms_total += d_ms;
                pending_ctx = 0;
            }

            if (drafts.empty()) {
                // Plain T=1 decode step (when ngram missed and DFlash2 disabled)
                auto st = d.run_forward_chunk(&anchor, 1, false, true, false, false);
                d.cached_tokens.push_back(anchor);
                gpu_sum += st.gpu_ms;
                steps_count += 1;
                anchor = sample_from_logits(0);
                res.output_tokens.push_back(anchor);
                history.push_back(anchor);
                if (on_token && !on_token(anchor)) break;
                if (is_stop_tok(anchor)) break;
                continue;
            }

            uint32_t k_use = std::min<uint32_t>(static_cast<uint32_t>(drafts.size()), rem);
            verify_blk.clear();
            verify_blk.push_back(anchor);
            for (uint32_t j = 0; j < k_use; ++j) verify_blk.push_back(drafts[j]);

            const uint32_t pos_before = d.cur_pos;
            const uint32_t T_ver = static_cast<uint32_t>(verify_blk.size());
            auto vst = d.run_forward_chunk(verify_blk.data(), T_ver, true, true, use_df, true);
            d.cached_tokens.insert(d.cached_tokens.end(), verify_blk.begin(), verify_blk.end());
            res.verify_ms_total += vst.wall_ms;
            gpu_sum += vst.gpu_ms;
            res.verify_steps += 1;
            steps_count += 1;
            res.total_drafted += k_use;

            const int32_t* target_preds = reinterpret_cast<const int32_t*>(d.argmaxOutBuf.contents);
            uint32_t n_match = 0;
            while (n_match < k_use && target_preds[n_match] == drafts[n_match]) {
                ++n_match;
            }
            res.total_accepted += n_match;

            emit_batch.clear();
            bool hit_stop = false;
            for (uint32_t j = 0; j < n_match && res.output_tokens.size() < opts.max_new_tokens; ++j) {
                int32_t tk = drafts[j];
                res.output_tokens.push_back(tk);
                history.push_back(tk);
                emit_batch.push_back(tk);
                if (is_stop_tok(tk)) { hit_stop = true; break; }
            }
            int32_t bonus_tok = target_preds[n_match];
            if (!hit_stop && res.output_tokens.size() < opts.max_new_tokens) {
                res.output_tokens.push_back(bonus_tok);
                history.push_back(bonus_tok);
                emit_batch.push_back(bonus_tok);
                if (is_stop_tok(bonus_tok)) hit_stop = true;
            }

            const uint32_t n_acc = n_match + 1u;
            if (n_acc < T_ver) {
                rollback_verify(pos_before, n_acc);
            }
            pending_ctx = use_df ? n_acc : 0u;
            anchor = bonus_tok;

            // ASYNC PREDRAFT OVERLAP: immediately launch next DFlash2 GPU command buffer BEFORE
            // calling Python streaming callbacks (which acquire GIL, decode UTF-8, emit SSE)!
            if (!hit_stop && res.output_tokens.size() < opts.max_new_tokens && use_df) {
                std::vector<int32_t> ng_peek;
                uint32_t rem_next = opts.max_new_tokens - static_cast<uint32_t>(res.output_tokens.size());
                if (!try_ngram_draft(std::min(verify_k, rem_next), ng_peek)) {
                    async_df_t0 = std::chrono::steady_clock::now();
                    df_draft_step(pending_ctx, anchor, ng_peek, false);
                    pending_ctx = 0;
                }
            }

            bool user_cancel = false;
            if (on_token) {
                for (int32_t tk : emit_batch) {
                    if (!on_token(tk)) { user_cancel = true; break; }
                }
            }
            if (hit_stop || user_cancel) {
                if (pending_cb != nil) {
                    [pending_cb waitUntilCompleted];
                    d.df_ctx_pos = pending_ctx_end;
                    pending_cb = nil;
                }
                break;
            }
        }
        // Flush any final pending_ctx into DFlash2 so next turn prefix reuse has synced df_ctx_pos!
        if (use_df && pending_ctx > 0) {
            df_ingest_only(pending_ctx);
        }
    } else {
        // Autoregressive T=1 with greedy or temperature/top-p/top-k/min-p sampling
        while (res.output_tokens.size() < opts.max_new_tokens) {
            auto st = d.run_forward_chunk(&anchor, 1, false, true, use_df, false);
            d.cached_tokens.push_back(anchor);
            if (use_df) df_ingest_only(1);
            gpu_sum += st.gpu_ms;
            steps_count += 1;
            anchor = sample_from_logits(0);
            res.output_tokens.push_back(anchor);
            history.push_back(anchor);
            if (on_token && !on_token(anchor)) break;
            if (is_stop_tok(anchor)) break;
        }
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    res.generated_tokens = static_cast<uint32_t>(res.output_tokens.size());
    res.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    uint32_t dec_toks = (res.generated_tokens > 1) ? (res.generated_tokens - 1) : 0;
    res.decode_tps = (dec_toks > 0 && res.decode_ms > 0.0) ? (dec_toks / (res.decode_ms / 1000.0)) : 0.0;
    res.avg_gpu_ms = (steps_count > 0) ? (gpu_sum / steps_count) : 0.0;
    res.mean_tokens_per_step = (steps_count > 0) ? (double(dec_toks) / steps_count) : 1.0;
    res.acceptance_rate = (res.total_drafted > 0) ? (100.0 * res.total_accepted / res.total_drafted) : 0.0;
    return res;
}

std::string Inkling2NativeEngine::device_info() const {
    return std::string([impl_->device.name UTF8String]) +
           " (maxWorkingSet=" +
           std::to_string(impl_->device.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0)) +
           " GiB, mmapPack=" +
           std::to_string(impl_->mmap_len / (1024.0 * 1024.0 * 1024.0)) +
           " GiB)";
}

BatchBenchStats Inkling2NativeEngine::generate_batch(
    const std::vector<std::vector<int32_t>>& prompts,
    uint32_t max_new_tokens,
    bool stop_on_eos
) {
    auto& d = *impl_;
    BatchBenchStats stats;
    if (prompts.empty()) return stats;
    const uint32_t C = static_cast<uint32_t>(prompts.size());
    if (C > 16u) {
        throw std::runtime_error("generate_batch supports C <= 16 concurrent sequences per batch");
    }
    stats.num_seqs = C;
    stats.outputs.resize(C);

    // 1. Lazy-allocate Paged-KV + Cascade + Sliding Batch Arena on demand!
    const uint32_t want_slots = std::max<uint32_t>(8u, C);
    if (!d.batch_ready || d.batch_max_slots < want_slots) {
        d.batch_max_slots = want_slots;
        d.batch_num_blocks = 512u; // 16,384 paged KV tokens across all 12 full-attn visits!
        PagedKvConfig kcfg;
        kcfg.block_size = kPagedKvBlockSize;
        kcfg.num_blocks = static_cast<int32_t>(d.batch_num_blocks);
        kcfg.eviction = PagedEvictionPolicy::Lru;
        kcfg.enable_prefix_cache = true;
        kcfg.enable_cow = true;
        kcfg.max_snapshot_bytes = 512ull << 20;
        d.kv_mgr = std::make_unique<PagedKVCacheManager>(kcfg);
        d.cascade_planner = std::make_unique<CascadePlanner>(64, 16);

        d.batch_visits.resize(d.cfg.schedule.size());
        for (size_t v = 0; v < d.cfg.schedule.size(); ++v) {
            const auto& vs = d.visits[v];
            auto& bv = d.batch_visits[v];
            bv.sliding = vs.sliding;
            bv.kv_format = vs.kv_format;
            bv.head_bytes = (bv.kv_format == 0u) ? 256u : ((bv.kv_format == 1u) ? 132u : 80u);
            size_t kv_bytes = bv.sliding
                ? (size_t(d.batch_max_slots) * d.cfg.sliding_window_size * d.cfg.num_key_value_heads * 256u)
                : (size_t(d.batch_num_blocks) * kPagedKvBlockSize * d.cfg.num_key_value_heads * bv.head_bytes);
            bv.k_pool = d.alloc_shared(kv_bytes);
            bv.v_pool = d.alloc_shared(kv_bytes);
            bv.conv_pool = d.alloc_shared(size_t(d.batch_max_slots) * vs.total_conv_bytes);
            bv.slot_stride_f32 = static_cast<uint32_t>(vs.total_conv_bytes / sizeof(float));
        }

        d.bSeqPosBuf        = d.alloc_shared(16 * sizeof(uint32_t));
        d.bSeqSlotsBuf      = d.alloc_shared(16 * sizeof(uint32_t));
        d.bBlockTablesBuf   = d.alloc_shared(16 * 256 * sizeof(int32_t));
        d.bSeqSharedKeysBuf = d.alloc_shared(16 * sizeof(uint32_t));
        d.bCascadeGroupsBuf = d.alloc_shared(8 * sizeof(CascadeGroupDesc));
        d.bCascadeSeqsBuf   = d.alloc_shared(16 * sizeof(int32_t));
        d.bPartMBuf         = d.alloc_shared(16 * 24 * sizeof(float));
        d.bPartLBuf         = d.alloc_shared(16 * 24 * sizeof(float));
        d.bPartOBuf         = d.alloc_shared(16 * 24 * 128 * sizeof(float));
        d.bCowSrcBuf        = d.alloc_shared(64 * sizeof(int32_t));
        d.bCowDstBuf        = d.alloc_shared(64 * sizeof(int32_t));
        d.batch_ready = true;
    }

    const uint32_t H = d.cfg.hidden_size;
    const uint32_t blocks_stride_f32 = d.max_T * H;
    const size_t   block_bytes = size_t(blocks_stride_f32) * sizeof(float);
    const float    attn_res_scale = 1.0f / std::sqrt(float(H));
    const float    sconv_scale = 1.0f / std::sqrt(float(d.cfg.sconv_kernel_size + 1));
    const float    dconv_scale = 1.0f / std::sqrt(float(2 * d.cfg.sconv_kernel_size + 1));
    const float    attn_scale = 1.0f / std::sqrt(float(d.cfg.head_dim));
    const bool     use_sb = (d.cfg.layout_version >= 2u && d.cfg.expert_bits == 3u);

    // Helper: execute GPU CoW block copies across all 12 full-attention visits
    auto run_cow_ops = [&](const std::vector<CopyOnWriteOp>& ops) {
        if (ops.empty()) return;
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(ops.size(), 64));
        int32_t* sptr = reinterpret_cast<int32_t*>(d.bCowSrcBuf.contents);
        int32_t* dptr = reinterpret_cast<int32_t*>(d.bCowDstBuf.contents);
        for (uint32_t i = 0; i < n; ++i) {
            sptr[i] = ops[i].src_block;
            dptr[i] = ops[i].dst_block;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [d.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:d.pso_paged_cow_copy];
            for (size_t v = 0; v < d.batch_visits.size(); ++v) {
                const auto& bv = d.batch_visits[v];
                if (bv.sliding) continue;
                PagedCowParams cp{n, static_cast<uint32_t>((kPagedKvBlockSize * d.cfg.num_key_value_heads * bv.head_bytes) / 4u)};
                [enc setBuffer:bv.k_pool offset:0 atIndex:0];
                [enc setBuffer:bv.v_pool offset:0 atIndex:1];
                [enc setBuffer:d.bCowSrcBuf offset:0 atIndex:2];
                [enc setBuffer:d.bCowDstBuf offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    };

    // Helper: capture hybrid conv + sliding KV BoundarySnapshot for slot `slot_id` at `snap_pos`
    auto capture_slot_snapshot = [&](uint32_t slot_id, uint32_t snap_pos) -> BoundarySnapshot {
        const uint32_t n_slide_rows = std::min(snap_pos, d.cfg.sliding_window_size);
        const size_t slide_row_bytes = size_t(d.cfg.num_key_value_heads) * 256u;
        size_t total_sz = sizeof(uint32_t);
        for (size_t v = 0; v < d.visits.size(); ++v) {
            total_sz += d.visits[v].total_conv_bytes;
            if (d.batch_visits[v].sliding) total_sz += size_t(n_slide_rows) * slide_row_bytes * 2u;
        }
        auto payload = std::make_shared<std::vector<uint8_t>>(total_sz);
        uint8_t* dst = payload->data();
        std::memcpy(dst, &n_slide_rows, sizeof(uint32_t));
        dst += sizeof(uint32_t);
        for (size_t v = 0; v < d.visits.size(); ++v) {
            const auto& vs = d.visits[v];
            const auto& bv = d.batch_visits[v];
            const uint8_t* csrc = static_cast<const uint8_t*>(bv.conv_pool.contents) + size_t(slot_id) * vs.total_conv_bytes;
            std::memcpy(dst, csrc, vs.total_conv_bytes);
            dst += vs.total_conv_bytes;
            if (bv.sliding && n_slide_rows > 0) {
                // Copy active sliding positions [snap_pos - n_slide_rows .. snap_pos - 1]
                const size_t slot_base = size_t(slot_id) * d.cfg.sliding_window_size * slide_row_bytes;
                const uint8_t* kbase = static_cast<const uint8_t*>(bv.k_pool.contents) + slot_base;
                const uint8_t* vbase = static_cast<const uint8_t*>(bv.v_pool.contents) + slot_base;
                for (uint32_t i = 0; i < n_slide_rows; ++i) {
                    uint32_t r = (snap_pos - n_slide_rows + i) & (d.cfg.sliding_window_size - 1u);
                    std::memcpy(dst, kbase + size_t(r) * slide_row_bytes, slide_row_bytes);
                    dst += slide_row_bytes;
                    std::memcpy(dst, vbase + size_t(r) * slide_row_bytes, slide_row_bytes);
                    dst += slide_row_bytes;
                }
            }
        }
        BoundarySnapshot snap;
        snap.pos = static_cast<int64_t>(snap_pos);
        snap.payload = std::move(payload);
        return snap;
    };

    // Helper: restore hybrid conv + sliding KV BoundarySnapshot into slot `slot_id`
    auto restore_slot_snapshot = [&](uint32_t slot_id, const BoundarySnapshot& snap) {
        const uint8_t* src = snap.payload->data();
        uint32_t n_slide_rows = 0;
        std::memcpy(&n_slide_rows, src, sizeof(uint32_t));
        src += sizeof(uint32_t);
        const uint32_t snap_pos = static_cast<uint32_t>(snap.pos);
        const size_t slide_row_bytes = size_t(d.cfg.num_key_value_heads) * 256u;
        for (size_t v = 0; v < d.visits.size(); ++v) {
            const auto& vs = d.visits[v];
            const auto& bv = d.batch_visits[v];
            uint8_t* cdst = static_cast<uint8_t*>(bv.conv_pool.contents) + size_t(slot_id) * vs.total_conv_bytes;
            std::memcpy(cdst, src, vs.total_conv_bytes);
            src += vs.total_conv_bytes;
            if (bv.sliding && n_slide_rows > 0) {
                const size_t slot_base = size_t(slot_id) * d.cfg.sliding_window_size * slide_row_bytes;
                uint8_t* kbase = static_cast<uint8_t*>(bv.k_pool.contents) + slot_base;
                uint8_t* vbase = static_cast<uint8_t*>(bv.v_pool.contents) + slot_base;
                for (uint32_t i = 0; i < n_slide_rows; ++i) {
                    uint32_t r = (snap_pos - n_slide_rows + i) & (d.cfg.sliding_window_size - 1u);
                    std::memcpy(kbase + size_t(r) * slide_row_bytes, src, slide_row_bytes);
                    src += slide_row_bytes;
                    std::memcpy(vbase + size_t(r) * slide_row_bytes, src, slide_row_bytes);
                    src += slide_row_bytes;
                }
            }
        }
    };

    // Helper: run ONE full 48-visit Metal 4 forward pass for EITHER:
    //   - Single-sequence paged prefill chunk (is_prefill_single = true, T = 1..64, slot = slot_id)
    //   - Continuous-batching multi-user decode (is_prefill_single = false, T = B concurrent seqs, with Cascade!)
    auto run_paged_forward = [&](
        const int32_t* toks,
        uint32_t T,
        bool is_prefill_single,
        uint32_t prefill_pos_start,
        uint32_t prefill_slot_id,
        uint32_t max_pos_end,
        uint32_t max_blks_per_seq,
        uint32_t num_cascade_groups,
        bool compute_logits,
        bool all_logits
    ) {
        std::memcpy(d.tokenIdsBuf.contents, toks, T * sizeof(int32_t));
        const uint32_t max_dist = std::min(d.cfg.rel_extent, max_pos_end);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [d.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. Embedding + RMSNorm
            {
                EmbedParams ep{T, H, d.cfg.embed_bits, (H * d.cfg.embed_bits) / 32u,
                               H / d.cfg.group_size, d.cfg.rms_norm_eps};
                [enc setComputePipelineState:d.pso_embed];
                [enc setBuffer:d.tokenIdsBuf offset:0 atIndex:0];
                [enc setBuffer:d.weightBuf offset:d.embed_ref.weight.offset atIndex:1];
                [enc setBuffer:d.weightBuf offset:d.embed_ref.scales.offset atIndex:2];
                [enc setBuffer:d.weightBuf offset:d.embed_ref.biases.offset atIndex:3];
                [enc setBuffer:d.weightBuf offset:d.embed_norm_w.offset atIndex:4];
                [enc setBuffer:d.hBuf offset:0 atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            id<MTLBuffer> curH = d.hBuf;
            id<MTLBuffer> nxtH = d.hNextBuf;
            uint32_t num_blocks = 0;
            bool saved_prelude = false;
            uint32_t prelude_num_blocks = 0;

            for (uint32_t visit = 0; visit < d.cfg.schedule.size(); ++visit) {
                const uint32_t li = d.cfg.schedule[visit].first;
                const uint32_t loop_pass = d.cfg.schedule[visit].second;
                const LayerWeights& lw = d.layers[li];
                const auto& vs = d.visits[visit];
                const auto& bv = d.batch_visits[visit];
                const size_t prefill_conv_base = size_t(prefill_slot_id) * vs.total_conv_bytes;

                if (li == d.cfg.loop_start && !saved_prelude) {
                    d.encode_copy_half(enc, curH, 0, d.preludeHBuf, 0, T * H);
                    prelude_num_blocks = num_blocks;
                    saved_prelude = true;
                } else if (li == d.cfg.loop_start) {
                    d.encode_copy_f32(enc, d.blocksBuf, size_t(prelude_num_blocks + 1) * block_bytes,
                                      d.bankBuf, 0, T * H);
                    UnitRmsParams urp{T, H, 1e-6f};
                    [enc setComputePipelineState:d.pso_unit_rms];
                    [enc setBuffer:curH offset:0 atIndex:0];
                    [enc setBuffer:d.bankBuf offset:block_bytes atIndex:1];
                    [enc setBytes:&urp length:sizeof(urp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    d.encode_copy_half(enc, d.preludeHBuf, 0, curH, 0, T * H);
                    num_blocks = prelude_num_blocks;
                }

                const bool has_messages = (loop_pass > 0u);
                const size_t hn_slot_offset = size_t(num_blocks) * block_bytes;

                if (has_messages) {
                    AttnResParams mp{};
                    mp.T = T; mp.H = H; mp.num_blocks = 1; mp.num_queries = 4;
                    mp.blocks_stride = blocks_stride_f32;
                    mp.partial_is_f32 = 1; mp.partial_already_unit = 1;
                    mp.do_norm = 0; mp.want_f32 = 0; mp.want_partial = 0;
                    mp.scale = attn_res_scale; mp.eps = 1e-6f;
                    [enc setComputePipelineState:d.pso_attn_res];
                    [enc setBuffer:d.bankBuf offset:0 atIndex:0];
                    [enc setBuffer:d.bankBuf offset:block_bytes atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.loop_message_query.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:lw.attn_norm_w.offset atIndex:3];
                    [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:d.messagesBuf offset:0 atIndex:5];
                    [enc setBuffer:d.blocksBuf offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                const uint32_t attn_Q = lw.sliding ? 1u : 3u;
                if (num_blocks == 0) {
                    Layer0PreParams lp{T, H, d.cfg.rms_norm_eps};
                    [enc setComputePipelineState:d.pso_layer0_pre];
                    [enc setBuffer:curH offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.attn_norm_w.offset atIndex:1];
                    [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:2];
                    [enc setBuffer:d.blocksBuf offset:0 atIndex:3];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (!has_messages) {
                    AttnResParams ap{};
                    ap.T = T; ap.H = H; ap.num_blocks = num_blocks; ap.num_queries = attn_Q;
                    ap.blocks_stride = blocks_stride_f32;
                    ap.partial_is_f32 = 0; ap.partial_already_unit = 0;
                    ap.do_norm = 1; ap.want_f32 = 0; ap.want_partial = lw.is_boundary ? 1u : 0u;
                    ap.scale = attn_res_scale; ap.eps = d.cfg.rms_norm_eps;
                    [enc setComputePipelineState:d.pso_attn_res];
                    [enc setBuffer:d.blocksBuf offset:0 atIndex:0];
                    [enc setBuffer:curH offset:0 atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.attn_input_query.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:lw.attn_norm_w.offset atIndex:3];
                    [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:d.normOutF32Buf offset:0 atIndex:5];
                    [enc setBuffer:d.blocksBuf offset:hn_slot_offset atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    AttnResParams ap{};
                    ap.T = T; ap.H = H; ap.num_blocks = num_blocks; ap.num_queries = attn_Q;
                    ap.blocks_stride = blocks_stride_f32;
                    ap.partial_is_f32 = 0; ap.partial_already_unit = 0;
                    ap.do_norm = 0; ap.want_f32 = 0; ap.want_partial = lw.is_boundary ? 1u : 0u;
                    ap.scale = attn_res_scale; ap.eps = 1e-6f;
                    [enc setComputePipelineState:d.pso_attn_res];
                    [enc setBuffer:d.blocksBuf offset:0 atIndex:0];
                    [enc setBuffer:curH offset:0 atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.attn_input_query.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:lw.attn_norm_w.offset atIndex:3];
                    [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:d.mixedBuf offset:0 atIndex:5];
                    [enc setBuffer:d.blocksBuf offset:hn_slot_offset atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    LoopDownParams ldp{T, H, d.cfg.gate_rank, 0u, lw.sliding ? 0u : 1u, lw.sliding ? 1u : 3u};
                    [enc setComputePipelineState:d.pso_loop_down];
                    [enc setBuffer:d.mixedBuf offset:0 atIndex:0];
                    [enc setBuffer:d.messagesBuf offset:0 atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.loop_down_t.offset atIndex:2];
                    [enc setBuffer:d.loopLowBuf offset:0 atIndex:3];
                    [enc setBytes:&ldp length:sizeof(ldp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(d.cfg.gate_rank, 3, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    LoopUpNormParams lup{T, H, d.cfg.gate_rank, 0u, lw.sliding ? 0u : 1u, lw.sliding ? 1u : 3u,
                                         lw.sliding ? 0u : 1u, 0u, d.cfg.rms_norm_eps};
                    [enc setComputePipelineState:d.pso_loop_up_mix];
                    [enc setBuffer:d.loopLowBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.loop_gf_t.offset atIndex:1];
                    [enc setBuffer:d.mixedBuf offset:0 atIndex:2];
                    [enc setBuffer:d.messagesBuf offset:0 atIndex:3];
                    [enc setBuffer:d.loopOvBuf offset:0 atIndex:4];
                    [enc setBytes:&lup length:sizeof(lup) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(H / 16u, 3, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:d.pso_rmsnorm_f2h];
                    [enc setBuffer:d.loopOvBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.attn_norm_w.offset atIndex:1];
                    [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:2];
                    [enc setBuffer:d.normOutF32Buf offset:0 atIndex:3];
                    [enc setBytes:&lup length:sizeof(lup) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(3, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2c. Attention Projections + Batched/Prefill Conv
                const size_t x_stride_bytes = size_t(T) * H * 2;
                if (lw.sliding) {
                    if (!has_messages) {
                        d.encode_qlinear(enc, d.normOutHalfBuf, 0, lw.in_proj, d.qkvProjBuf, 0,
                                         T, H, 8600, 0, 8600, 0, d.cfg.attn_bits);
                    } else if (T == 1) {
                        QLinearParams qp{T, H, 8600, 0, 8600, 0, d.cfg.attn_bits, (H * d.cfg.attn_bits) / 32u, H / d.cfg.group_size};
                        [enc setComputePipelineState:d.pso_qlinear_looped];
                        [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.in_proj.weight.offset atIndex:1];
                        [enc setBuffer:d.weightBuf offset:lw.in_proj.scales.offset atIndex:2];
                        [enc setBuffer:d.weightBuf offset:lw.in_proj.biases.offset atIndex:3];
                        [enc setBuffer:d.qkvProjBuf offset:0 atIndex:4];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(8600u, 16u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (T >= 16 && d.cfg.attn_bits == 4u && d.pso_q4_mpp_looped != nil) {
                        QLinearParams qp{T, H, 8600, 0, 8600, 0, d.cfg.attn_bits, (H * d.cfg.attn_bits) / 32u, H / d.cfg.group_size};
                        [enc setComputePipelineState:d.pso_q4_mpp_looped];
                        [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.in_proj.weight.offset atIndex:1];
                        [enc setBuffer:d.weightBuf offset:lw.in_proj.scales.offset atIndex:2];
                        [enc setBuffer:d.weightBuf offset:lw.in_proj.biases.offset atIndex:3];
                        [enc setBuffer:d.qkvProjBuf offset:0 atIndex:4];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(8600u, 64u), ceil_div(T, 64u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        d.encode_qlinear(enc, d.normOutHalfBuf, 0, lw.in_proj, d.qkvProjBuf, 0, T, H, 8600, 0, 3072, 0, d.cfg.attn_bits);
                        d.encode_qlinear(enc, d.normOutHalfBuf, x_stride_bytes, lw.in_proj, d.qkvProjBuf, 0, T, H, 8600, 3072, 1024, 3072, d.cfg.attn_bits);
                        d.encode_qlinear(enc, d.normOutHalfBuf, 2 * x_stride_bytes, lw.in_proj, d.qkvProjBuf, 0, T, H, 8600, 4096, 1024, 4096, d.cfg.attn_bits);
                        d.encode_qlinear(enc, d.normOutHalfBuf, 0, lw.in_proj, d.qkvProjBuf, 0, T, H, 8600, 5120, 3480, 5120, d.cfg.attn_bits);
                    }

                    if (is_prefill_single) {
                        ShortConvParams kcp{T, 1024, 8600, 3072, 0, 0, 0, 0, sconv_scale};
                        [enc setComputePipelineState:d.pso_short_conv];
                        [enc setBuffer:d.qkvProjBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.k_conv.offset atIndex:1];
                        [enc setBuffer:bv.conv_pool offset:prefill_conv_base + vs.off_k atIndex:2];
                        [enc setBuffer:curH offset:0 atIndex:3];
                        [enc setBuffer:d.kConvOutBuf offset:0 atIndex:4];
                        [enc setBuffer:d.vConvOutBuf offset:0 atIndex:5];
                        [enc setBuffer:vs.hist_buf offset:vs.hoff_k atIndex:6];
                        [enc setBytes:&kcp length:sizeof(kcp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        ShortConvParams vcp{T, 1024, 8600, 4096, 0, 1, 0, 0, sconv_scale};
                        [enc setComputePipelineState:d.pso_short_conv];
                        [enc setBuffer:d.qkvProjBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.v_conv.offset atIndex:1];
                        [enc setBuffer:bv.conv_pool offset:prefill_conv_base + vs.off_v atIndex:2];
                        [enc setBuffer:curH offset:0 atIndex:3];
                        [enc setBuffer:d.kConvOutBuf offset:0 atIndex:4];
                        [enc setBuffer:d.vConvOutBuf offset:0 atIndex:5];
                        [enc setBuffer:vs.hist_buf offset:vs.hoff_v atIndex:6];
                        [enc setBytes:&vcp length:sizeof(vcp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        BatchedShortConvParams kcp{T, 1024, 8600, 3072, 0, 0, 0, bv.slot_stride_f32, uint32_t(vs.off_k / 4), sconv_scale};
                        [enc setComputePipelineState:d.pso_short_conv_b];
                        [enc setBuffer:d.qkvProjBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.k_conv.offset atIndex:1];
                        [enc setBuffer:bv.conv_pool offset:0 atIndex:2];
                        [enc setBuffer:d.bSeqSlotsBuf offset:0 atIndex:3];
                        [enc setBuffer:curH offset:0 atIndex:4];
                        [enc setBuffer:d.kConvOutBuf offset:0 atIndex:5];
                        [enc setBuffer:d.vConvOutBuf offset:0 atIndex:6];
                        [enc setBytes:&kcp length:sizeof(kcp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        BatchedShortConvParams vcp{T, 1024, 8600, 4096, 0, 1, 0, bv.slot_stride_f32, uint32_t(vs.off_v / 4), sconv_scale};
                        [enc setComputePipelineState:d.pso_short_conv_b];
                        [enc setBuffer:d.qkvProjBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.v_conv.offset atIndex:1];
                        [enc setBuffer:bv.conv_pool offset:0 atIndex:2];
                        [enc setBuffer:d.bSeqSlotsBuf offset:0 atIndex:3];
                        [enc setBuffer:curH offset:0 atIndex:4];
                        [enc setBuffer:d.kConvOutBuf offset:0 atIndex:5];
                        [enc setBuffer:d.vConvOutBuf offset:0 atIndex:6];
                        [enc setBytes:&vcp length:sizeof(vcp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    d.encode_qlinear(enc, d.normOutHalfBuf, 0, lw.q_proj, d.qkvProjBuf, 0, T, H, 6552, 0, 6552, 0, d.cfg.attn_bits);
                    d.encode_qlinear(enc, d.normOutHalfBuf, x_stride_bytes, lw.k_proj, d.kProjBuf, 0, T, H, 1056, 0, 1056, 0, d.cfg.attn_bits);
                    d.encode_qlinear(enc, d.normOutHalfBuf, 2 * x_stride_bytes, lw.v_proj, d.vProjBuf, 0, T, H, 1056, 0, 1056, 0, d.cfg.attn_bits);

                    if (is_prefill_single) {
                        DynConvParams kdp{T, 1024, 1056, d.cfg.num_key_value_heads, 0, 0, dconv_scale};
                        [enc setComputePipelineState:d.pso_dyn_conv];
                        [enc setBuffer:d.kProjBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.k_static.offset atIndex:1];
                        [enc setBuffer:bv.conv_pool offset:prefill_conv_base + vs.off_k atIndex:2];
                        [enc setBuffer:d.kConvOutBuf offset:0 atIndex:3];
                        [enc setBuffer:d.vConvOutBuf offset:0 atIndex:4];
                        [enc setBuffer:vs.hist_buf offset:vs.hoff_k atIndex:5];
                        [enc setBytes:&kdp length:sizeof(kdp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        DynConvParams vdp{T, 1024, 1056, d.cfg.num_key_value_heads, 1, 0, dconv_scale};
                        [enc setComputePipelineState:d.pso_dyn_conv];
                        [enc setBuffer:d.vProjBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.v_static.offset atIndex:1];
                        [enc setBuffer:bv.conv_pool offset:prefill_conv_base + vs.off_v atIndex:2];
                        [enc setBuffer:d.kConvOutBuf offset:0 atIndex:3];
                        [enc setBuffer:d.vConvOutBuf offset:0 atIndex:4];
                        [enc setBuffer:vs.hist_buf offset:vs.hoff_v atIndex:5];
                        [enc setBytes:&vdp length:sizeof(vdp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        BatchedDynConvParams kdp{T, 1024, 1056, d.cfg.num_key_value_heads, 0, bv.slot_stride_f32, uint32_t(vs.off_k / 4), dconv_scale};
                        [enc setComputePipelineState:d.pso_dyn_conv_b];
                        [enc setBuffer:d.kProjBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.k_static.offset atIndex:1];
                        [enc setBuffer:bv.conv_pool offset:0 atIndex:2];
                        [enc setBuffer:d.bSeqSlotsBuf offset:0 atIndex:3];
                        [enc setBuffer:d.kConvOutBuf offset:0 atIndex:4];
                        [enc setBuffer:d.vConvOutBuf offset:0 atIndex:5];
                        [enc setBytes:&kdp length:sizeof(kdp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        BatchedDynConvParams vdp{T, 1024, 1056, d.cfg.num_key_value_heads, 1, bv.slot_stride_f32, uint32_t(vs.off_v / 4), dconv_scale};
                        [enc setComputePipelineState:d.pso_dyn_conv_b];
                        [enc setBuffer:d.vProjBuf offset:0 atIndex:0];
                        [enc setBuffer:d.weightBuf offset:lw.v_static.offset atIndex:1];
                        [enc setBuffer:bv.conv_pool offset:0 atIndex:2];
                        [enc setBuffer:d.bSeqSlotsBuf offset:0 atIndex:3];
                        [enc setBuffer:d.kConvOutBuf offset:0 atIndex:4];
                        [enc setBuffer:d.vConvOutBuf offset:0 atIndex:5];
                        [enc setBytes:&vdp length:sizeof(vdp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }

                // 2d. Batched QKV Post + Paged/Sliding KV Store
                {
                    BatchedQkvPostParams qp{
                        T, is_prefill_single ? 1u : 0u, prefill_pos_start,
                        lw.sliding ? 8600u : 6552u, lw.sliding ? 5120u : 3072u,
                        lw.sliding ? 1u : 0u, bv.kv_format, max_blks_per_seq,
                        d.cfg.qk_l2_clip_threshold, d.cfg.rel_l2_clip_threshold,
                        d.cfg.log_scaling_n_floor, d.cfg.log_scaling_alpha
                    };
                    [enc setComputePipelineState:d.pso_qkv_post_b];
                    [enc setBuffer:d.qkvProjBuf offset:0 atIndex:0];
                    [enc setBuffer:d.kConvOutBuf offset:0 atIndex:1];
                    [enc setBuffer:d.vConvOutBuf offset:0 atIndex:2];
                    [enc setBuffer:d.weightBuf offset:lw.q_scale.offset atIndex:3];
                    [enc setBuffer:d.weightBuf offset:lw.r_scale.offset atIndex:4];
                    [enc setBuffer:d.qBuf offset:0 atIndex:5];
                    [enc setBuffer:d.rBuf offset:0 atIndex:6];
                    [enc setBuffer:bv.k_pool offset:0 atIndex:7];
                    [enc setBuffer:bv.v_pool offset:0 atIndex:8];
                    [enc setBuffer:d.bSeqPosBuf offset:0 atIndex:9];
                    [enc setBuffer:d.bSeqSlotsBuf offset:0 atIndex:10];
                    [enc setBuffer:d.bBlockTablesBuf offset:0 atIndex:11];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(64, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 2e. Relative Bias Projection
                {
                    RelProjParams rp{T, max_dist, d.cfg.rel_extent};
                    [enc setComputePipelineState:d.pso_rel_proj];
                    [enc setBuffer:d.rBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.rel_proj.offset atIndex:1];
                    [enc setBuffer:d.relBuf offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(max_dist, 32u), 24, T)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 2f. Multi-Family Cascade Shared-Prefix Phase 1 (full-attention batched decode!)
                if (!lw.sliding && !is_prefill_single && num_cascade_groups > 0) {
                    BatchedCascadePhase1Params cp1{num_cascade_groups, bv.kv_format, max_blks_per_seq, d.cfg.rel_extent, attn_scale};
                    [enc setComputePipelineState:d.pso_attn_cascade_p1];
                    [enc setBuffer:d.qBuf offset:0 atIndex:0];
                    [enc setBuffer:bv.k_pool offset:0 atIndex:1];
                    [enc setBuffer:bv.v_pool offset:0 atIndex:2];
                    [enc setBuffer:d.relBuf offset:0 atIndex:3];
                    [enc setBuffer:d.bBlockTablesBuf offset:0 atIndex:4];
                    [enc setBuffer:d.bSeqPosBuf offset:0 atIndex:5];
                    [enc setBuffer:d.bCascadeGroupsBuf offset:0 atIndex:6];
                    [enc setBuffer:d.bCascadeSeqsBuf offset:0 atIndex:7];
                    [enc setBuffer:d.bPartMBuf offset:0 atIndex:8];
                    [enc setBuffer:d.bPartLBuf offset:0 atIndex:9];
                    [enc setBuffer:d.bPartOBuf offset:0 atIndex:10];
                    [enc setBytes:&cp1 length:sizeof(cp1) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(num_cascade_groups, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // 2f-2. Paged / Sliding Attention + Cascade Combine + Virtual Sink + Sigmoid Output Gate
                {
                    BatchedAttnDecodeParams adp{
                        T, is_prefill_single ? 1u : 0u, prefill_pos_start,
                        lw.sliding ? 1u : 0u, bv.kv_format,
                        lw.sliding ? d.cfg.sliding_window_size : 0u, d.cfg.rel_extent,
                        lw.sliding ? 8600u : 6552u, lw.sliding ? 5504u : 3456u,
                        lw.sliding ? 8576u : 6528u, max_blks_per_seq, attn_scale
                    };
                    [enc setComputePipelineState:d.pso_attn_decode_b];
                    [enc setBuffer:d.qBuf offset:0 atIndex:0];
                    [enc setBuffer:bv.k_pool offset:0 atIndex:1];
                    [enc setBuffer:bv.v_pool offset:0 atIndex:2];
                    [enc setBuffer:d.relBuf offset:0 atIndex:3];
                    [enc setBuffer:d.qkvProjBuf offset:0 atIndex:4];
                    [enc setBuffer:d.bSeqPosBuf offset:0 atIndex:5];
                    [enc setBuffer:d.bSeqSlotsBuf offset:0 atIndex:6];
                    [enc setBuffer:d.bBlockTablesBuf offset:0 atIndex:7];
                    [enc setBuffer:d.bSeqSharedKeysBuf offset:0 atIndex:8];
                    [enc setBuffer:d.bPartMBuf offset:0 atIndex:9];
                    [enc setBuffer:d.bPartLBuf offset:0 atIndex:10];
                    [enc setBuffer:d.bPartOBuf offset:0 atIndex:11];
                    [enc setBuffer:d.attnGatedBuf offset:0 atIndex:12];
                    [enc setBytes:&adp length:sizeof(adp) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(24, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                if (lw.is_boundary) num_blocks += 1;

                // 2g. o_proj
                d.encode_qlinear(enc, d.attnGatedBuf, 0, lw.o_proj, d.oProjOutBuf, 0, T, 3072, H, 0, H, 0, d.cfg.attn_bits);

                // 2h. attn_conv + residual
                if (is_prefill_single) {
                    ShortConvParams acp{T, H, H, 0, lw.is_boundary ? 0u : 1u, 1, 0, 0, sconv_scale};
                    [enc setComputePipelineState:d.pso_short_conv];
                    [enc setBuffer:d.oProjOutBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.attn_conv.offset atIndex:1];
                    [enc setBuffer:bv.conv_pool offset:prefill_conv_base + vs.off_attn atIndex:2];
                    [enc setBuffer:curH offset:0 atIndex:3];
                    [enc setBuffer:d.oProjOutBuf offset:0 atIndex:4];
                    [enc setBuffer:d.residualBuf offset:0 atIndex:5];
                    [enc setBuffer:vs.hist_buf offset:vs.hoff_attn atIndex:6];
                    [enc setBytes:&acp length:sizeof(acp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 256u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    BatchedShortConvParams acp{T, H, H, 0, lw.is_boundary ? 0u : 1u, 1, 0, bv.slot_stride_f32, uint32_t(vs.off_attn / 4), sconv_scale};
                    [enc setComputePipelineState:d.pso_short_conv_b];
                    [enc setBuffer:d.oProjOutBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.attn_conv.offset atIndex:1];
                    [enc setBuffer:bv.conv_pool offset:0 atIndex:2];
                    [enc setBuffer:d.bSeqSlotsBuf offset:0 atIndex:3];
                    [enc setBuffer:curH offset:0 atIndex:4];
                    [enc setBuffer:d.oProjOutBuf offset:0 atIndex:5];
                    [enc setBuffer:d.residualBuf offset:0 atIndex:6];
                    [enc setBytes:&acp length:sizeof(acp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 256u), T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2i. MLP AttnRes + Loop Controller
                if (!has_messages) {
                    AttnResParams mp{};
                    mp.T = T; mp.H = H; mp.num_blocks = num_blocks; mp.num_queries = 1;
                    mp.blocks_stride = blocks_stride_f32;
                    mp.partial_is_f32 = 1; mp.partial_already_unit = 0;
                    mp.do_norm = 1; mp.want_f32 = 1; mp.want_partial = 0;
                    mp.scale = attn_res_scale; mp.eps = d.cfg.rms_norm_eps;
                    [enc setComputePipelineState:d.pso_attn_res];
                    [enc setBuffer:d.blocksBuf offset:0 atIndex:0];
                    [enc setBuffer:d.residualBuf offset:0 atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.mlp_input_query.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:lw.mlp_norm_w.offset atIndex:3];
                    [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:d.normOutF32Buf offset:0 atIndex:5];
                    [enc setBuffer:d.blocksBuf offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    AttnResParams mp{};
                    mp.T = T; mp.H = H; mp.num_blocks = num_blocks; mp.num_queries = 1;
                    mp.blocks_stride = blocks_stride_f32;
                    mp.partial_is_f32 = 1; mp.partial_already_unit = 0;
                    mp.do_norm = 0; mp.want_f32 = 0; mp.want_partial = 0;
                    mp.scale = attn_res_scale; mp.eps = 1e-6f;
                    [enc setComputePipelineState:d.pso_attn_res];
                    [enc setBuffer:d.blocksBuf offset:0 atIndex:0];
                    [enc setBuffer:d.residualBuf offset:0 atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.mlp_input_query.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:lw.mlp_norm_w.offset atIndex:3];
                    [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:4];
                    [enc setBuffer:d.mixedBuf offset:0 atIndex:5];
                    [enc setBuffer:d.blocksBuf offset:0 atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    LoopDownParams ldp{T, H, d.cfg.gate_rank, 3u, 0u, 1u};
                    [enc setComputePipelineState:d.pso_loop_down];
                    [enc setBuffer:d.mixedBuf offset:0 atIndex:0];
                    [enc setBuffer:d.messagesBuf offset:0 atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.loop_down_t.offset atIndex:2];
                    [enc setBuffer:d.loopLowBuf offset:0 atIndex:3];
                    [enc setBytes:&ldp length:sizeof(ldp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(d.cfg.gate_rank, 1, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    LoopUpNormParams lup{T, H, d.cfg.gate_rank, 3u, 0u, 1u, 0u, 1u, d.cfg.rms_norm_eps};
                    [enc setComputePipelineState:d.pso_loop_up_mix];
                    [enc setBuffer:d.loopLowBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.loop_gf_t.offset atIndex:1];
                    [enc setBuffer:d.mixedBuf offset:0 atIndex:2];
                    [enc setBuffer:d.messagesBuf offset:0 atIndex:3];
                    [enc setBuffer:d.loopOvBuf offset:0 atIndex:4];
                    [enc setBytes:&lup length:sizeof(lup) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(H / 16u, 1, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:d.pso_rmsnorm_f2h];
                    [enc setBuffer:d.loopOvBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.mlp_norm_w.offset atIndex:1];
                    [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:2];
                    [enc setBuffer:d.normOutF32Buf offset:0 atIndex:3];
                    [enc setBytes:&lup length:sizeof(lup) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2j. Router
                {
                    RouterParams rp{T, H, d.cfg.n_routed_experts, d.cfg.num_experts_per_tok, d.cfg.route_scale};
                    [enc setComputePipelineState:d.pso_router_gemv];
                    [enc setBuffer:d.normOutF32Buf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.router_weight.offset atIndex:1];
                    [enc setBuffer:d.routerLogitsBuf offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(d.cfg.n_routed_experts / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:d.pso_router_select];
                    [enc setBuffer:d.routerLogitsBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:lw.router_bias.offset atIndex:1];
                    [enc setBuffer:d.routerIndsBuf offset:0 atIndex:2];
                    [enc setBuffer:d.routerWeightsBuf offset:0 atIndex:3];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // 2k. Batched Expert-Grouped MoE (amortizes shared experts across concurrent users!)
                MoeParams moep{T, 0, d.cfg.mlp_gate_softcap, d.cfg.mlp_up_softcap, sconv_scale};
                const uint32_t max_segs = std::min(T * 8u, 128u + T * 2u);
                [enc setComputePipelineState:d.pso_moe_build_segs];
                [enc setBuffer:d.routerIndsBuf offset:0 atIndex:0];
                [enc setBuffer:d.segExpIdsBuf offset:0 atIndex:1];
                [enc setBuffer:d.segStartsBuf offset:0 atIndex:2];
                [enc setBuffer:d.segEndsBuf offset:0 atIndex:3];
                [enc setBuffer:d.segTokIdsBuf offset:0 atIndex:4];
                [enc setBuffer:d.segPairOutBuf offset:0 atIndex:5];
                [enc setBuffer:d.segMetaBuf offset:0 atIndex:6];
                [enc setBytes:&T length:sizeof(T) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:d.pso_moe_w13_grp];
                [enc setBuffer:d.normOutHalfBuf offset:0 atIndex:0];
                if (use_sb) {
                    [enc setBuffer:d.weightBuf offset:lw.w13_sb.offset atIndex:1];
                    [enc setBuffer:d.segExpIdsBuf offset:0 atIndex:2];
                    [enc setBuffer:d.segStartsBuf offset:0 atIndex:3];
                    [enc setBuffer:d.segEndsBuf offset:0 atIndex:4];
                    [enc setBuffer:d.segTokIdsBuf offset:0 atIndex:5];
                    [enc setBuffer:d.segPairOutBuf offset:0 atIndex:6];
                    [enc setBuffer:d.segMetaBuf offset:0 atIndex:7];
                    [enc setBuffer:d.moeActBuf offset:0 atIndex:8];
                    [enc setBytes:&moep length:sizeof(moep) atIndex:9];
                } else {
                    [enc setBuffer:d.weightBuf offset:lw.w13.weight.offset atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.w13.scales.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:lw.w13.biases.offset atIndex:3];
                    [enc setBuffer:d.segExpIdsBuf offset:0 atIndex:4];
                    [enc setBuffer:d.segStartsBuf offset:0 atIndex:5];
                    [enc setBuffer:d.segEndsBuf offset:0 atIndex:6];
                    [enc setBuffer:d.segTokIdsBuf offset:0 atIndex:7];
                    [enc setBuffer:d.segPairOutBuf offset:0 atIndex:8];
                    [enc setBuffer:d.segMetaBuf offset:0 atIndex:9];
                    [enc setBuffer:d.moeActBuf offset:0 atIndex:10];
                    [enc setBytes:&moep length:sizeof(moep) atIndex:11];
                }
                [enc dispatchThreadgroups:MTLSizeMake(72, max_segs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:d.pso_moe_w2_grp];
                [enc setBuffer:d.moeActBuf offset:0 atIndex:0];
                if (use_sb) {
                    [enc setBuffer:d.weightBuf offset:lw.w2_sb.offset atIndex:1];
                    [enc setBuffer:d.segExpIdsBuf offset:0 atIndex:2];
                    [enc setBuffer:d.segStartsBuf offset:0 atIndex:3];
                    [enc setBuffer:d.segEndsBuf offset:0 atIndex:4];
                    [enc setBuffer:d.segPairOutBuf offset:0 atIndex:5];
                    [enc setBuffer:d.segMetaBuf offset:0 atIndex:6];
                    [enc setBuffer:d.moeZBuf offset:0 atIndex:7];
                } else {
                    [enc setBuffer:d.weightBuf offset:lw.w2.weight.offset atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.w2.scales.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:lw.w2.biases.offset atIndex:3];
                    [enc setBuffer:d.segExpIdsBuf offset:0 atIndex:4];
                    [enc setBuffer:d.segStartsBuf offset:0 atIndex:5];
                    [enc setBuffer:d.segEndsBuf offset:0 atIndex:6];
                    [enc setBuffer:d.segPairOutBuf offset:0 atIndex:7];
                    [enc setBuffer:d.segMetaBuf offset:0 atIndex:8];
                    [enc setBuffer:d.moeZBuf offset:0 atIndex:9];
                }
                [enc dispatchThreadgroups:MTLSizeMake(144, max_segs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (is_prefill_single) {
                    [enc setComputePipelineState:d.pso_moe_sum_conv];
                    [enc setBuffer:d.moeZBuf offset:0 atIndex:0];
                    [enc setBuffer:d.routerWeightsBuf offset:0 atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.mlp_conv.offset atIndex:2];
                    [enc setBuffer:bv.conv_pool offset:prefill_conv_base + vs.off_mlp atIndex:3];
                    [enc setBuffer:d.residualBuf offset:0 atIndex:4];
                    [enc setBuffer:nxtH offset:0 atIndex:5];
                    [enc setBuffer:vs.hist_buf offset:vs.hoff_mlp atIndex:6];
                    [enc setBytes:&moep length:sizeof(moep) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 256u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    BatchedMoeSumParams msp{T, bv.slot_stride_f32, uint32_t(vs.off_mlp / 4), sconv_scale};
                    [enc setComputePipelineState:d.pso_moe_sum_conv_b];
                    [enc setBuffer:d.moeZBuf offset:0 atIndex:0];
                    [enc setBuffer:d.routerWeightsBuf offset:0 atIndex:1];
                    [enc setBuffer:d.weightBuf offset:lw.mlp_conv.offset atIndex:2];
                    [enc setBuffer:bv.conv_pool offset:0 atIndex:3];
                    [enc setBuffer:d.bSeqSlotsBuf offset:0 atIndex:4];
                    [enc setBuffer:d.residualBuf offset:0 atIndex:5];
                    [enc setBuffer:nxtH offset:0 atIndex:6];
                    [enc setBytes:&msp length:sizeof(msp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 256u), T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                std::swap(curH, nxtH);
            }

            // 3. Final Readout
            {
                AttnResParams fp{};
                fp.T = T; fp.H = H; fp.num_blocks = num_blocks; fp.num_queries = 1;
                fp.blocks_stride = blocks_stride_f32;
                fp.partial_is_f32 = 0; fp.partial_already_unit = 0;
                fp.do_norm = 1; fp.want_f32 = 0; fp.want_partial = 0;
                fp.scale = attn_res_scale; fp.eps = d.cfg.rms_norm_eps;
                [enc setComputePipelineState:d.pso_attn_res];
                [enc setBuffer:d.blocksBuf offset:0 atIndex:0];
                [enc setBuffer:curH offset:0 atIndex:1];
                [enc setBuffer:d.weightBuf offset:d.final_input_query.offset atIndex:2];
                [enc setBuffer:d.weightBuf offset:d.final_norm_w.offset atIndex:3];
                [enc setBuffer:d.finalHiddenBuf offset:0 atIndex:4];
                [enc setBuffer:d.normOutF32Buf offset:0 atIndex:5];
                [enc setBuffer:d.blocksBuf offset:0 atIndex:6];
                [enc setBytes:&fp length:sizeof(fp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 4. LM Head + GPU Argmax
            if (compute_logits) {
                const uint32_t T_out = all_logits ? T : 1u;
                LmHeadParams lmp{T, H, d.cfg.unpadded_vocab_size, d.cfg.head_bits,
                                 (H * d.cfg.head_bits) / 32u, H / d.cfg.group_size,
                                 d.cfg.final_logit_softcapping, all_logits ? 0u : 1u};
                if (all_logits && T > 1 && d.cfg.head_bits == 4u) {
                    [enc setComputePipelineState:d.pso_lm_head_q4_sgmm];
                    [enc setBuffer:d.finalHiddenBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.weight.offset atIndex:1];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.scales.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.biases.offset atIndex:3];
                    [enc setBuffer:d.logitsBuf offset:0 atIndex:4];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d.cfg.unpadded_vocab_size, 32u), ceil_div(T, 8u), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:d.pso_lm_head];
                    [enc setBuffer:d.finalHiddenBuf offset:0 atIndex:0];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.weight.offset atIndex:1];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.scales.offset atIndex:2];
                    [enc setBuffer:d.weightBuf offset:d.lm_head_ref.biases.offset atIndex:3];
                    [enc setBuffer:d.logitsBuf offset:0 atIndex:4];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d.cfg.unpadded_vocab_size, 16u), T_out, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                ArgmaxParams amp{T_out, d.cfg.unpadded_vocab_size};
                [enc setComputePipelineState:d.pso_argmax1];
                [enc setBuffer:d.logitsBuf offset:0 atIndex:0];
                [enc setBuffer:d.argmaxPartValBuf offset:0 atIndex:1];
                [enc setBuffer:d.argmaxPartIdxBuf offset:0 atIndex:2];
                [enc setBytes:&amp length:sizeof(amp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, T_out, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:d.pso_argmax2];
                [enc setBuffer:d.argmaxPartValBuf offset:0 atIndex:0];
                [enc setBuffer:d.argmaxPartIdxBuf offset:0 atIndex:1];
                [enc setBuffer:d.argmaxOutBuf offset:0 atIndex:2];
                [enc setBytes:&amp length:sizeof(amp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error != nil) {
                throw std::runtime_error(std::string("Metal batch error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
    };

    // 2. Radix Trie Prefix Matching + Paged Prefill across all C sequences!
    struct ActiveSeq {
        uint32_t user_idx;
        int32_t  seq_id;
        uint32_t slot_id;
        uint32_t cur_pos;
        int32_t  next_tok;
    };
    std::vector<ActiveSeq> active;
    active.reserve(C);

    const auto t_pre0 = std::chrono::steady_clock::now();
    for (uint32_t u = 0; u < C; ++u) {
        const auto& pt = prompts[u];
        if (pt.empty()) continue;
        stats.total_prompt_tokens += static_cast<uint32_t>(pt.size());
        const int32_t seq_id = d.batch_next_seq_id++;
        const uint32_t slot_id = u;

        // Zero slot's conv buffers cleanly
        for (size_t v = 0; v < d.visits.size(); ++v) {
            uint8_t* cptr = static_cast<uint8_t*>(d.batch_visits[v].conv_pool.contents) + size_t(slot_id) * d.visits[v].total_conv_bytes;
            std::memset(cptr, 0, d.visits[v].total_conv_bytes);
        }

        // Check Radix Trie for a resumable shared prefix (strictly < pt.size() so we compute logits on final token!)
        uint32_t start_pos = 0;
        std::vector<int32_t> bt;
        if (pt.size() > 1) {
            auto pm = d.kv_mgr->match_prefix(pt.data(), static_cast<int64_t>(pt.size() - 1), /*require_snapshot=*/true);
            if (pm.resumable_tokens > 0 && pm.snapshot.payload) {
                if (d.kv_mgr->attach_prefix(seq_id, pt.data(), pm.resumable_tokens, bt)) {
                    restore_slot_snapshot(slot_id, pm.snapshot);
                    start_pos = static_cast<uint32_t>(pm.resumable_tokens);
                    stats.total_cached_prefix_tokens += start_pos;
                    stats.radix_prefix_hits += 1;
                }
            }
        }

        // Allocate physical KV blocks for full prompt length
        std::vector<CopyOnWriteOp> cow_ops;
        if (!d.kv_mgr->allocate_slots(seq_id, static_cast<int64_t>(pt.size()), cow_ops, bt)) {
            throw std::runtime_error("PagedKVCacheManager out of physical KV blocks during prefill");
        }
        run_cow_ops(cow_ops);

        // Upload single-seq metadata for paged prefill
        reinterpret_cast<uint32_t*>(d.bSeqSlotsBuf.contents)[0] = slot_id;
        reinterpret_cast<uint32_t*>(d.bSeqSharedKeysBuf.contents)[0] = 0u;
        const uint32_t max_blks = static_cast<uint32_t>(bt.size());
        std::memcpy(d.bBlockTablesBuf.contents, bt.data(), max_blks * sizeof(int32_t));

        // Detect shared block-aligned prefix boundary with peer prompts in this batch so User 0
        // saves a BoundarySnapshot at the exact system-prompt boundary (zero wasted prefill for peers!)
        uint32_t peer_shared_pos = 0;
        for (uint32_t v = u + 1; v < C; ++v) {
            size_t mlen = std::min(pt.size(), prompts[v].size());
            size_t k = 0;
            while (k + 1 < mlen && pt[k] == prompts[v][k]) ++k;
            uint32_t blk_aligned = (static_cast<uint32_t>(k) / kPagedKvBlockSize) * kPagedKvBlockSize;
            peer_shared_pos = std::max(peer_shared_pos, blk_aligned);
        }
        uint32_t tail_commit_pos = ((static_cast<uint32_t>(pt.size()) - 1u) / kPagedKvBlockSize) * kPagedKvBlockSize;
        std::vector<uint32_t> commit_stops;
        if (peer_shared_pos > start_pos && peer_shared_pos >= kPagedKvBlockSize) {
            commit_stops.push_back(peer_shared_pos);
        }
        if (tail_commit_pos > start_pos && tail_commit_pos >= kPagedKvBlockSize &&
            (commit_stops.empty() || commit_stops.back() != tail_commit_pos)) {
            commit_stops.push_back(tail_commit_pos);
        }
        size_t stop_idx = 0;

        uint32_t pos = start_pos;
        while (pos < pt.size()) {
            uint32_t target_end = (stop_idx < commit_stops.size()) ? commit_stops[stop_idx] : static_cast<uint32_t>(pt.size());
            uint32_t chunk = std::min<uint32_t>(d.max_T, target_end - pos);
            bool is_last = (pos + chunk == pt.size());
            run_paged_forward(pt.data() + pos, chunk, /*is_prefill_single=*/true, pos, slot_id,
                              pos + chunk, max_blks, 0u, is_last, false);
            pos += chunk;
            if (stop_idx < commit_stops.size() && pos == commit_stops[stop_idx]) {
                auto snap = capture_slot_snapshot(slot_id, pos);
                d.kv_mgr->commit_prefix(seq_id, pt.data(), pos, &snap);
                stop_idx += 1;
            }
        }

        int32_t first_tok = reinterpret_cast<const int32_t*>(d.argmaxOutBuf.contents)[0];
        stats.outputs[u].reserve(max_new_tokens);
        stats.outputs[u].push_back(first_tok);
        stats.total_generated_tokens += 1;

        if (max_new_tokens > 1 && !(stop_on_eos && first_tok == static_cast<int32_t>(d.cfg.eos_token_id))) {
            active.push_back(ActiveSeq{u, seq_id, slot_id, static_cast<uint32_t>(pt.size()), first_tok});
        } else {
            d.kv_mgr->release_sequence(seq_id);
        }
    }
    const auto t_pre1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    // 3. Continuous Batching Decode Loop (Multi-Family Cascade + Batched SGMM + Expert-Grouped MoE!)
    const auto t_dec0 = std::chrono::steady_clock::now();
    uint32_t decode_toks = 0;
    std::vector<int32_t> step_toks;
    std::vector<int32_t> active_seq_ids;
    std::vector<int32_t> active_lens;
    std::vector<int32_t> flat_bt;
    CascadePlan cplan;

    while (!active.empty()) {
        const uint32_t B = static_cast<uint32_t>(active.size());
        step_toks.resize(B);
        active_seq_ids.resize(B);
        active_lens.resize(B);

        uint32_t* pos_ptr  = reinterpret_cast<uint32_t*>(d.bSeqPosBuf.contents);
        uint32_t* slot_ptr = reinterpret_cast<uint32_t*>(d.bSeqSlotsBuf.contents);
        uint32_t* sh_ptr   = reinterpret_cast<uint32_t*>(d.bSeqSharedKeysBuf.contents);
        uint32_t max_pos_end = 0;

        for (uint32_t b = 0; b < B; ++b) {
            std::vector<CopyOnWriteOp> cow_ops;
            std::vector<int32_t> bt_tmp;
            if (!d.kv_mgr->allocate_slots(active[b].seq_id, static_cast<int64_t>(active[b].cur_pos + 1u), cow_ops, bt_tmp)) {
                throw std::runtime_error("PagedKVCacheManager out of physical KV blocks during decode");
            }
            run_cow_ops(cow_ops);
            step_toks[b] = active[b].next_tok;
            active_seq_ids[b] = active[b].seq_id;
            active_lens[b] = static_cast<int32_t>(active[b].cur_pos + 1u);
            pos_ptr[b] = active[b].cur_pos;
            slot_ptr[b] = active[b].slot_id;
            sh_ptr[b] = 0u;
            max_pos_end = std::max(max_pos_end, active[b].cur_pos + 1u);
        }

        // Build Multi-Family CascadePlan directly from PagedKVCacheManager!
        uint32_t max_blks = 0;
        int32_t n_fams = d.cascade_planner->build_plan_from_manager(
            *d.kv_mgr, active_seq_ids, active_lens, 3u, cplan, flat_bt, max_blks
        );
        if (n_fams > 0) {
            stats.cascade_families = std::max<uint32_t>(stats.cascade_families, static_cast<uint32_t>(n_fams));
            CascadeGroupDesc* gptr = reinterpret_cast<CascadeGroupDesc*>(d.bCascadeGroupsBuf.contents);
            int32_t* sptr = reinterpret_cast<int32_t*>(d.bCascadeSeqsBuf.contents);
            for (int32_t g = 0; g < n_fams; ++g) {
                gptr[g].ref_seq = cplan.groups[g].ref_seq;
                gptr[g].shared_blks = cplan.groups[g].shared_prefix_keys / kPagedKvBlockSize;
                gptr[g].row_start = cplan.groups[g].row_start;
                gptr[g].num_rows = cplan.groups[g].num_rows;
                for (int32_t r = 0; r < cplan.groups[g].num_rows; ++r) {
                    int32_t b_idx = cplan.packed_row_to_seq[cplan.groups[g].row_start + r];
                    sptr[cplan.groups[g].row_start + r] = b_idx;
                    sh_ptr[b_idx] = static_cast<uint32_t>(cplan.groups[g].shared_prefix_keys);
                }
            }
        }
        std::memcpy(d.bBlockTablesBuf.contents, flat_bt.data(), flat_bt.size() * sizeof(int32_t));

        // Execute ONE single Metal 4 command buffer for ALL B concurrent users!
        run_paged_forward(step_toks.data(), B, /*is_prefill_single=*/false, 0u, 0u,
                          max_pos_end, max_blks, static_cast<uint32_t>(std::max(0, n_fams)), true, true);
        stats.decode_steps += 1;

        const int32_t* preds = reinterpret_cast<const int32_t*>(d.argmaxOutBuf.contents);
        std::vector<ActiveSeq> next_active;
        next_active.reserve(B);
        for (uint32_t b = 0; b < B; ++b) {
            int32_t tok = preds[b];
            auto& seq = active[b];
            seq.cur_pos += 1u;
            seq.next_tok = tok;
            stats.outputs[seq.user_idx].push_back(tok);
            stats.total_generated_tokens += 1;
            decode_toks += 1;

            bool done = (stats.outputs[seq.user_idx].size() >= max_new_tokens) ||
                        (stop_on_eos && tok == static_cast<int32_t>(d.cfg.eos_token_id));
            if (done) {
                d.kv_mgr->release_sequence(seq.seq_id);
            } else {
                next_active.push_back(seq);
            }
        }
        active.swap(next_active);
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    stats.agg_decode_tps = (stats.decode_ms > 0.0) ? (decode_toks / (stats.decode_ms / 1000.0)) : 0.0;
    stats.per_user_decode_tps = (C > 0) ? (stats.agg_decode_tps / C) : 0.0;
    return stats;
}

} // namespace cspeed_metal
