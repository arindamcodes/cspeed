#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cspeed_metal {

struct Inkling2Config {
    uint32_t hidden_size = 2304;
    uint32_t num_hidden_layers = 24;
    uint32_t vocab_size = 201024;
    uint32_t unpadded_vocab_size = 200058;
    uint32_t eos_token_id = 200006;
    uint32_t num_attention_heads = 24;
    uint32_t num_key_value_heads = 8;
    uint32_t head_dim = 128;
    uint32_t sliding_window_size = 1024;
    uint32_t d_rel = 16;
    uint32_t rel_extent = 1024;
    uint32_t sconv_kernel_size = 4;
    float rms_norm_eps = 1e-6f;
    float qk_l2_clip_threshold = 22.627417f;
    float rel_l2_clip_threshold = 8.0f;
    float log_scaling_n_floor = 8192.0f;
    float log_scaling_alpha = 0.1f;
    uint32_t n_routed_experts = 128;
    uint32_t num_experts_per_tok = 8;
    uint32_t intermediate_size = 1152;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    float final_logit_softcapping = 30.0f;
    uint32_t n_layers_per_attn_res_block = 6;
    uint32_t loop_start = 6;
    uint32_t loop_end = 18;
    uint32_t num_passes = 3;
    uint32_t gate_rank = 64;
    uint32_t attn_bits = 4;
    uint32_t head_bits = 4;
    uint32_t embed_bits = 8;
    uint32_t expert_bits = 3;
    uint32_t group_size = 64;
    uint32_t layout_version = 1; // 1 = planar (weight/scales/biases), 2 = Basalt interleaved superblocks!
    std::vector<uint8_t> sliding_mask;
    std::vector<std::pair<uint32_t, uint32_t>> schedule; // (layer_idx, loop_pass)
};

struct NativeStepStats {
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    int32_t next_token = 0;
};

struct NativeBenchStats {
    uint32_t prompt_tokens = 0;
    uint32_t cached_prompt_tokens = 0;
    uint32_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    double avg_gpu_ms = 0.0;
    // Speculative decoding metrics (populated by generate_speculative_greedy / generate_stream)
    uint32_t verify_steps = 0;
    uint32_t total_drafted = 0;
    uint32_t total_accepted = 0;
    uint32_t ngram_hits = 0;
    double mean_tokens_per_step = 1.0;
    double acceptance_rate = 0.0;
    double draft_ms_total = 0.0;
    double verify_ms_total = 0.0;
    std::vector<int32_t> output_tokens;
};

struct GenerateOptions {
    uint32_t max_new_tokens = 256;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    float min_p = 0.0f;
    uint64_t seed = 0;
    bool stop_on_eos = true;
    std::vector<int32_t> stop_tokens;
    bool use_dflash2 = true;      // use Native DFlash2 when loaded & temperature == 0
    bool use_ngram = true;        // Basalt zero-compute N-gram prompt-lookup drafter
    uint32_t verify_k = 4;
    uint32_t draft_block = 8;
    uint32_t multistep_k = 1;       // GPU-driven multi-step CB decode (1..8) when non-speculative greedy
    bool reuse_prefix_cache = true; // skip re-prefill if prompt extends previous prefix!
};

struct BatchBenchStats {
    uint32_t num_seqs = 0;
    uint32_t total_prompt_tokens = 0;
    uint32_t total_cached_prefix_tokens = 0;
    uint32_t total_generated_tokens = 0;
    uint32_t radix_prefix_hits = 0;
    uint32_t cascade_families = 0;
    uint32_t decode_steps = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double agg_decode_tps = 0.0;
    double per_user_decode_tps = 0.0;
    std::vector<std::vector<int32_t>> outputs;
};

// Standalone Pure Metal 4 C++20 / Objective-C++ Inkling-2-Mini Engine
// - Zero Python / Zero MLX in the hot path
// - Zero-copy mmap() -> MTLBuffer weight loading (<50 ms)
// - Static Unified Memory arena + Single MTLCommandBuffer per decode step
class Inkling2NativeEngine {
public:
    Inkling2NativeEngine(
        const std::string& pack_path,
        const std::string& shader_path,
        uint32_t max_seq_len = 4096,
        uint32_t max_batch_tokens = 64,
        uint32_t full_kv_format = 0  // 0 = FP16, 1 = INT8 (1.94x smaller), 2 = NVFP4-E2M1 (3.2x smaller!)
    );
    ~Inkling2NativeEngine();

    Inkling2NativeEngine(const Inkling2NativeEngine&) = delete;
    Inkling2NativeEngine& operator=(const Inkling2NativeEngine&) = delete;

    // Reset KV caches and short-conv states to position 0
    void reset();

    // Forward a batch of tokens (T >= 1). Advances KV position by T.
    // Returns argmax token for the last position (or all positions if all_logits=true).
    NativeStepStats forward(
        const std::vector<int32_t>& token_ids,
        bool compute_all_logits = false,
        bool capture_dflash_features = false
    );

    // Fast T=1 decode step (single command buffer, zero vector allocations)
    NativeStepStats decode_one(int32_t token_id, bool capture_dflash_features = false);

    // Rollback KV cache position and conv states by `n_reject` tokens (for speculative verify!)
    // Requires that the preceding forward() was called with `save_verify_rollback = true`
    void save_conv_snapshot();
    void rollback_to(uint32_t new_pos);

    // Copy last computed logits [T_out, unpadded_vocab] to host float vector
    std::vector<float> get_logits(uint32_t t_idx = 0) const;

    // Copy captured DFlash2 target features [4, T, 2304] as float16 raw uint16s (or fp32)
    // Visits captured: [5, 23, 41, 48]
    std::vector<float> get_captured_features(uint32_t T) const;

    // Copy final pre-lm_head hidden state [T, 2304] as fp32 (for layer/readout parity debugging)
    std::vector<float> get_last_hidden(uint32_t T = 1) const;

    // Run a pure C++ greedy generation loop with zero Python overhead!
    NativeBenchStats generate_greedy(
        const std::vector<int32_t>& prompt_tokens,
        uint32_t max_new_tokens,
        bool stop_on_eos = true
    );

    // GPU-Driven Multi-Step Command Buffer Decode (Metal equivalent of CUDA Graph replay!)
    // Chains `steps_per_cb` (1..16) consecutive T=1 decode steps inside ONE MTLCommandBuffer!
    NativeBenchStats generate_multistep_greedy(
        const std::vector<int32_t>& prompt_tokens,
        uint32_t max_new_tokens,
        uint32_t steps_per_cb = 8,
        bool stop_on_eos = true
    );

    // Load Pure Metal 4 C++20 DFlash2 speculative block drafter (.cspeed-dflash2 pack)
    void load_dflash2(const std::string& dflash_pack_path);

    // Run 100% Pure Metal 4 C++20 Speculative Decoding with DFlash2 (zero Python/MLX!)
    // Guarantees 100% exact greedy token parity with generate_greedy!
    NativeBenchStats generate_speculative_greedy(
        const std::vector<int32_t>& prompt_tokens,
        uint32_t max_new_tokens,
        uint32_t verify_k = 4,
        uint32_t draft_block = 8,
        bool stop_on_eos = true
    );

    // Production streaming generation with:
    //  - Exact prefix KV + conv + DFlash2 reuse across multi-turn chats
    //  - Hybrid Basalt N-gram (0.01ms) + Native DFlash2 speculative decoding
    //  - Greedy (GPU argmax) OR Temperature/Top-P/Top-K/Min-P sampling
    //  - Real-time per-token callback (return false to cancel early!)
    NativeBenchStats generate_stream(
        const std::vector<int32_t>& prompt_tokens,
        const GenerateOptions& opts,
        std::function<bool(int32_t)> on_token = nullptr
    );

    // Pure Metal 4 C++20 Continuous Batching (C=1..16) powered by:
    //   - Modular MAX PagedKVCacheManager (32-token blocks, Radix Trie prefix sharing, CoW, LRU)
    //   - Multi-Family CascadePlanner + inkling2_attn_cascade_prefix_phase1
    //   - Batched simdgroup_matrix QKV/O/LMHead + Expert-Grouped Basalt Superblock MoE!
    BatchBenchStats generate_batch(
        const std::vector<std::vector<int32_t>>& prompts,
        uint32_t max_new_tokens = 128,
        bool stop_on_eos = true
    );

    bool has_dflash2() const;

    // Profile exact per-stage GPU time (ms) for a single T=1 decode step
    std::string profile_decode_step(int32_t token_id);

    uint32_t current_pos() const;
    uint32_t max_seq_len() const;
    uint32_t full_kv_format() const;
    size_t kv_cache_bytes() const;
    const Inkling2Config& config() const;
    std::string device_info() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cspeed_metal
