// src/models/gemma4/session_internal.hpp - one conversation of Gemma 4: its caches (a window ring per sliding-window layer, a cell
// per position for each full layer) and the forward of a decode window, replayed from a CUDA graph per window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per row, the
// experts compute per (row, slot) entry, the attention splits a row's keys by its own key count and the glue runs a block
// per row. The positions and tokens are read on the card, and the full layers' launch bound (a power of two of keys)
// only sizes their grid. A batch window (docs/architecture/batching.md) is the same forward over several sessions' rows, each
// segment's attention reading and writing its own session's caches.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "basalt/program/expert_spill.hpp"
#include "models/gemma4/experts.hpp"
#include "models/gemma4/model.hpp"
#include "models/gemma4/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {

namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions
// with the KV pool: the device memory a slot's own graphs take while it runs, counted in the pool's budget

// The forward scratch every session of the model shares (one call at a time: each call syncs its stream before it
// returns, and a batch window syncs every session's stream before it starts) for R rows, and the batch windows' graphs.
// The main one holds a batch window's rows and the prompt path; `side` a decode window's, for a slot's short prompt chunk
// read beside the batch windows (on the reading thread).  One session runs no batch window and reads nothing beside one:
// it has neither `side` nor the batch logits.
struct Shared {
    int R = kRows;
    float *x = nullptr, *tmp = nullptr, *mlp = nullptr, *xr = nullptr, *xn = nullptr;   // [R][E]
    float *q = nullptr, *k = nullptr, *v = nullptr, *qp = nullptr;                      // [R][qmax] / [R][kmax]
    float *g = nullptr, *u = nullptr;                                                   // [R][n_ff_pad]
    void* act = nullptr;                                                                // wgemm activations
    wg::Workspace ws;   // the NVFP4 MLP products' split-K sums (FP8 products take none: the drafters' chains never touch it)
    float *rlog = nullptr, *rw = nullptr;
    int32_t* ids = nullptr;
    void* xq = nullptr;                                                                 // q8_1 of the experts' input
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* ex_rows = nullptr;                                                           // [R * k][E]
    // Blackwell NVFP4 Tensor-Core MoE decode buffers (used when rows >= 64 and all experts are on GPU)
    int32_t *bounds = nullptr, *tile_off = nullptr, *blk_off = nullptr;
    int32_t *fp4_tok = nullptr, *fp4_dst = nullptr, *fp4_exp = nullptr;
    void* sort_scr = nullptr;
    void *a4x = nullptr, *a4h = nullptr;
    float *gsx = nullptr, *gsh = nullptr, *moe_h = nullptr;
    float* attn_scr = nullptr;
    float* blog = nullptr;                                                              // a batch's logits [R][V]
    int32_t* io = nullptr;                                                              // tokens [R], positions [R]
    bk::WindowSegs* at_d = nullptr;                                                     // slot-agnostic batch segment table
    bk::WindowSegs* at_h = nullptr;                                                     // pinned host staging
    SegKv* seg_kv_d = nullptr;                                                          // [n_layers][kWindowSegsMax]
    SegKv* seg_kv_h = nullptr;                                                          // pinned host staging
    std::vector<const void*> last_seg_ss;                                               // cached session pointers for seg_kv_d
    // Multi-Family Shared-Prefix Cascade TC attention state (main decode batch)
    CascadePlan* cascade_d = nullptr;
    CascadePlan* cascade_h = nullptr;
    int cascade_total_tiles = 0;
    int cascade_swa_tiles = 0;
    int cascade_prefix_splits = 0;
    int cascade_tail_splits = 1;
    bool cascade_has_independent = false;
    std::vector<const uint8_t*> cascade_k_i8;                                           // [n_layers * kMaxCascadeGroups]
    std::vector<const uint8_t*> cascade_v_t_fp8;                                        // [n_layers * kMaxCascadeGroups]
    int32_t* pick_all_d = nullptr;                                                      // [R] fused batched picks
    int32_t* pick_all_h = nullptr;                                                      // pinned [R]
    uint64_t logits_gen = 0;
    bool batch_rows_checked = false;
    bool batch_rows_sampled = false;
    std::vector<bk::SamplerParams> batch_row_params;
    // Wide Batched Assistant Drafter (runs all active sessions' draft steps in one CUDA graph with Cascade TC attention)
    struct BatchedDrafter {
        int max_s = 0;
        float *in = nullptr, *hs = nullptr, *q = nullptr, *qp = nullptr, *att = nullptr, *tmp = nullptr, *xn = nullptr;
        float *gt = nullptr, *up = nullptr, *h = nullptr, *mlp = nullptr, *logits = nullptr;
        float *lp = nullptr, *lp_scr = nullptr, *attn_scr = nullptr;
        void* act = nullptr;
        int32_t *pos_d = nullptr, *seen_d = nullptr, *tok_d = nullptr;                  // tok_d: [(kRows + 1) * max_s]
        const float** tap_ptrs_d = nullptr;                                             // [max_s]
        bk::WindowSegs* at_d = nullptr;
        SegKv* seg_kv_d = nullptr;                                                      // [n_draft_layers][kWindowSegsMax]
        CascadePlan* cascade_d = nullptr;
        int32_t *pos_h = nullptr, *seen_h = nullptr, *anchor_h = nullptr, *tok_h = nullptr;
        float* lp_h = nullptr;
        const float** tap_ptrs_h = nullptr;
        bk::WindowSegs* at_h = nullptr;
        SegKv* seg_kv_h = nullptr;
        CascadePlan* cascade_h = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t done_ev = nullptr;
        bool synced = true;
        int last_count = 0;
        int last_at_n = 0;
        std::vector<const void*> last_ss;
        model::GraphLru<core::CapturedGraph> graphs{32};
        std::set<model::GraphLru<core::CapturedGraph>::Key> direct;
        int cascade_total_tiles = 0;
        int cascade_swa_tiles = 0;
        int cascade_prefix_splits = 0;
        int cascade_tail_splits = 1;
        bool cascade_has_independent = false;
        const uint8_t* cascade_k_i8[kMaxCascadeGroups] = {};
        const uint8_t* cascade_v_t_fp8[kMaxCascadeGroups] = {};
    } bd;
    model::BatchShared batch;
    PromptPath prompt;
    std::unique_ptr<Shared> side;
    const Gemma4Model* owner = nullptr;   // registered the prompt path as the image encoder's lender
    std::vector<void*> bufs;
    std::vector<void*> pinned;
    // session.cpp
    ~Shared();
    bool init(const Gemma4Model& m, int rows, bool main, std::string& err);
    template <class F>
    void g_alloc(F& f, int64_t R, int64_t FF) {
        g = f(R * FF), u = f(R * FF);
    }
};

// A session's drafter state: the chain's buffers (the drafts of several sessions may be in flight at once, each on its
// session's stream), its staged inputs and its graphs by draft count.
struct Drafts {
    float *in = nullptr, *hs = nullptr, *q = nullptr, *qp = nullptr, *att = nullptr, *tmp = nullptr, *xn = nullptr;
    float *gt = nullptr, *up = nullptr, *h = nullptr, *mlp = nullptr, *logits = nullptr, *lp = nullptr, *lp_scr = nullptr;
    float* attn_scr = nullptr;
    void* act = nullptr;
    int32_t* io = nullptr;          // [0] pos, [1] pos - 1, [2..] the anchor then each draft
    int32_t* io_h = nullptr;        // pinned
    float* lp_h = nullptr;          // pinned: each draft's log probability row
    std::map<int, core::CapturedGraph> graphs;
    std::set<int> direct;
    int pending = 0;
    int batch_slot = -1;
    int batch_stride = 0;
};

class Session final : public model::BatchSession {
public:
    explicit Session(Gemma4Model& m) : m_(m), g_(m.geo()) {}
    // session.cpp
    ~Session() override;
    bool init(std::string& err);
    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;

    int batch_rows() const override { return sh_->R; }

protected:
    // the hooks of the shared driver (model/batch_driver.hpp)
    const char* batch_name() const override { return "gemma4"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string&) override;
    bool batch_key_per_seg() const override { return false; }
    bool batch_key_leader_only() const override { return true; }
    cudaEvent_t batch_ready_event() const override { return ready_ev_; }
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
public:
    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    void images_done() override { m_.encoder().release(); }
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) override;
    // session_decode.cpp
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    std::string info_words() const override;
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    model::Result set_low_memory(bool, int64_t&) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;

    // ---- the assistant drafter: its drafts after an anchor read the model's state at the row before it (the tap of the
    // last window) and the caches of the model's last layer of each kind, all at the anchor's position.
    int max_window() const override { return m_.drafter() ? std::clamp(m_.flags().spec, 1, kRows) : 1; }
    int max_verify_window() const override { return kRows; }
    bool copy_drafts() const override { return max_window() > 1; }   // prompt lookup: any window's rows verify alike
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override;
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;
    uint64_t shared_prefix_id() const { return shared_prefix_id_; }
    int64_t shared_prefix_len() const { return shared_prefix_len_; }

    // ---- conversations: the full layers' cells by position (save_cells / restore_cells), the window rings by checkpoint
    // (running_state). A checkpoint at `pos` holds a ring's cells of the window's positions before `pos`, the only ones a
    // row at `pos` or later reads; the ring holds them while the session has not run more than kChunk rows past `pos`.
    size_t ring_bytes(int l) const { return (size_t) caches_[(size_t) l].cap * cell_bytes(l); }
    // session_state.cpp
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;

    int cell_format() const { return m_.kv_type() == KvType::F8 ? 1 : 3; }   // 3: fp16, 1: E4M3
    size_t cell_bytes(int l) const;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells_from(const std::vector<core::ConversationKv>& kv, int64_t from_pos, int64_t positions) override;
    bool copies_cells() const override { return !pooled_.empty(); }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    bool vram_prefix_enabled() const override;
    int64_t vram_prefix_match(const int32_t* tokens, int64_t n_tokens) override;
    model::Result vram_prefix_restore(const int32_t* tokens, int64_t prefix_tokens) override;
    void vram_prefix_pin(const int32_t* tokens, int64_t n_tokens) override;
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    int prefill_window_rows() const override { return pooled_.empty() ? 0 : kChunk; }
    bool prefill_yieldable() const override { return !pooled_.empty(); }
    int prompt_fold_window() const override { return !pooled_.empty() ? max_window() : 1; }
    // with experts off the card a chunk's prompt path takes the tier's copies for its staging (PromptPath::begin shrinks
    // it): its chunks read between the windows, which run on the whole tier
    int prefill_beside_rows() const override { return m_.experts_off() ? std::numeric_limits<int>::max() : 1; }
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    size_t cells_bytes_layer(int l) const { return (g_.shape(l).one ? 1 : 2) * (size_t) m_.context() * cell_bytes(l); }
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;

private:
    static model::Result stale() {
        return {model::Status::Error, "gemma4: a failed read left the conversation's state unknown: start it over or restore a checkpoint"};
    }
    // session_forward.cpp
    void* alloc(size_t bytes, bool& ok);
    static int64_t full_keys_of(int64_t last);
    int64_t stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions, const bk::WindowSegs* wsegs = nullptr);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    bool launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    bool check(std::string& err);
    KvSegs kv_segs(int l) const;
    void attn_rows(const Attn& a, int64_t qd, int rows);
    void product(const Mat& m, float* y, int64_t ld_y, int rows);
    void body(int rows, int head, int64_t full_keys, float* logits, float* tap);
    void dproduct(const Mat& m, const float* x, int64_t ld_x, float* y, bool row_scales = false);
    void draft_chain(int n);
    void draft_batch_chain(int count, int steps, int64_t full_keys);
    float* active_logits() const { return batch_logits_ ? batch_logits_ : logits_; }
    core::HeadRows head_rows() const { return {active_logits(), stream_, d_hist_, history_len_}; }
    bool draw_setup(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st);
    static bool greedy_window(const model::BatchView& v);
    static bool batch_fused_greedy(const model::BatchView& v);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st);
    bool ensure_writable_from(int64_t pos, std::string& err);

    Gemma4Model& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ready_ev_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    std::vector<SegKv> caches_;              // [layer]
    core::PooledKv pooled_;                  // with the KV pool: the full layers' cells, the rings and the logits
    std::shared_ptr<Shared> sh_;
    Shared* x_ = nullptr;                    // the scratch this session's forward runs on: sh_'s, or its side one
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: full layers' bound, head rows, rows
    std::set<uint64_t> direct_;                        // the shapes whose first window has run
    const model::BatchView* view_ = nullptr;
    bool solo_cascade_ = false;
    float* logits_ = nullptr;
    float* batch_logits_ = nullptr;
    uint64_t logits_gen_ = 0;
    float* lp_ = nullptr;
    float* tap_ = nullptr;                   // the last window's rows' final normed states (with a drafter)
    int64_t win_pos_ = 0;                    // the last window's first position and rows
    int win_rows_ = 0;
    uint64_t shared_prefix_id_ = 0;          // VMM shared prefix family ID (0 = independent)
    int64_t shared_prefix_len_ = 0;          // shared prefix token count for Cascade TC attention
    Drafts ds_;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    core::HeadDraws draws_;                  // the request's bias and the requests on the last window's head rows
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
};

}  // namespace basalt::models::gemma4
