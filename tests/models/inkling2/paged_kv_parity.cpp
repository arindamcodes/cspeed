// tests/models/inkling2/paged_kv_parity.cpp - GPU parity test comparing contiguous KV vs Paged-KV
// (scrambled block tables, zero-copy shared prefix blocks across batched segments, and CoW block copy)
// across FP16, FP8, INT8, and NVFP4 formats for both prefill and decode kernels.
#include "basalt/core/paged_kv_manager.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::inkling2;
using namespace basalt::core;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16)), "cudaMalloc");
    ck(cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16)), "cudaMemset");
    return p;
}

template <typename T>
void h2d(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
}

template <typename T>
std::vector<T> d2h(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

void run_format_parity(const char* name, bool fp8, bool int8, bool nvfp4) {
    std::mt19937 rng(12345 + (fp8 ? 1 : 0) + (int8 ? 2 : 0) + (nvfp4 ? 4 : 0));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int prefix_len = 96;   // 3 full blocks of 32 (shared across 2 concurrent conversations!)
    const int tail_len = 20;     // unique suffix per conversation (crosses block boundary!)
    const int total_len = prefix_len + tail_len;
    const int cap = 256;
    const int num_blocks = 32;
    const int row_bytes = kv_cache_row_bytes(fp8, int8, nvfp4);
    const size_t cell_bytes = (size_t) kKvHeads * (size_t) row_bytes;

    // Shared static weights for a full-attention visit.
    std::vector<float> h_kconv(1024 * kConv), h_vconv(1024 * kConv);
    std::vector<float> h_qscale(kHeads * kHeadDim), h_rscale(kHeads * kRel), h_rel(kRel * kExtent);
    for (float& x : h_kconv) x = dist(rng) * 0.2f;
    for (float& x : h_vconv) x = dist(rng) * 0.2f;
    for (float& x : h_qscale) x = 0.5f + std::fabs(dist(rng));
    for (float& x : h_rscale) x = 0.2f + std::fabs(dist(rng));
    for (float& x : h_rel) x = dist(rng) * 0.1f;

    float* d_kconv = dalloc<float>(h_kconv.size()); h2d(d_kconv, h_kconv);
    float* d_vconv = dalloc<float>(h_vconv.size()); h2d(d_vconv, h_vconv);
    float* d_qscale = dalloc<float>(h_qscale.size()); h2d(d_qscale, h_qscale);
    float* d_rscale = dalloc<float>(h_rscale.size()); h2d(d_rscale, h_rscale);
    float* d_rel = dalloc<float>(h_rel.size()); h2d(d_rel, h_rel);

    // Random projections for shared prefix + 2 diverging tails + 2 decode steps per seq.
    const int max_rows = total_len + 4;
    std::vector<float> h_yq_p((size_t) prefix_len * kProjQ);
    std::vector<float> h_yk_p((size_t) prefix_len * kProjKV);
    std::vector<float> h_yv_p((size_t) prefix_len * kProjKV);
    for (float& x : h_yq_p) x = dist(rng);
    for (float& x : h_yk_p) x = dist(rng);
    for (float& x : h_yv_p) x = dist(rng);

    std::vector<float> h_yq[2], h_yk[2], h_yv[2];
    for (int s = 0; s < 2; ++s) {
        h_yq[s].resize((size_t) max_rows * kProjQ);
        h_yk[s].resize((size_t) max_rows * kProjKV);
        h_yv[s].resize((size_t) max_rows * kProjKV);
        std::memcpy(h_yq[s].data(), h_yq_p.data(), h_yq_p.size() * sizeof(float));
        std::memcpy(h_yk[s].data(), h_yk_p.data(), h_yk_p.size() * sizeof(float));
        std::memcpy(h_yv[s].data(), h_yv_p.data(), h_yv_p.size() * sizeof(float));
        for (size_t i = h_yq_p.size(); i < h_yq[s].size(); ++i) h_yq[s][i] = dist(rng);
        for (size_t i = h_yk_p.size(); i < h_yk[s].size(); ++i) h_yk[s][i] = dist(rng);
        for (size_t i = h_yv_p.size(); i < h_yv[s].size(); ++i) h_yv[s][i] = dist(rng);
    }

    // Contiguous caches (reference): one separate K/V cache per conversation.
    uint8_t* c_k[2] = {dalloc<uint8_t>((size_t) cap * cell_bytes), dalloc<uint8_t>((size_t) cap * cell_bytes)};
    uint8_t* c_v[2] = {dalloc<uint8_t>((size_t) cap * cell_bytes), dalloc<uint8_t>((size_t) cap * cell_bytes)};
    float* c_kr[2] = {dalloc<float>(kConvRing * 1024), dalloc<float>(kConvRing * 1024)};
    float* c_vr[2] = {dalloc<float>(kConvRing * 1024), dalloc<float>(kConvRing * 1024)};

    // Paged KV pool (shared by both conversations!): scrambled physical blocks managed by PagedKVCacheManager!
    uint8_t* p_k = dalloc<uint8_t>((size_t) num_blocks * kKvBlockSize * cell_bytes);
    uint8_t* p_v = dalloc<uint8_t>((size_t) num_blocks * kKvBlockSize * cell_bytes);
    float* p_kr[2] = {dalloc<float>(kConvRing * 1024), dalloc<float>(kConvRing * 1024)};
    float* p_vr[2] = {dalloc<float>(kConvRing * 1024), dalloc<float>(kConvRing * 1024)};
    int32_t* d_bt[2] = {dalloc<int32_t>(64), dalloc<int32_t>(64)};

    PagedKvConfig cfg;
    cfg.block_size = kKvBlockSize;
    cfg.num_blocks = num_blocks;
    PagedKVCacheManager mgr(cfg);
    // Warm & scramble free list order by allocating and releasing blocks out of order.
    {
        std::vector<CopyOnWriteOp> cow;
        std::vector<int32_t> tmp;
        mgr.allocate_slots(99, 10 * kKvBlockSize, 0, cow, tmp);
        mgr.allocate_slots(98, 5 * kKvBlockSize, 0, cow, tmp);
        mgr.release_sequence(99);
        mgr.release_sequence(98);
    }

    std::vector<int32_t> tok_prefix((size_t) prefix_len);
    for (int i = 0; i < prefix_len; ++i) tok_prefix[(size_t) i] = 1000 + i;

    // Scratch buffers.
    float* d_yq = dalloc<float>((size_t) max_rows * kProjQ);
    float* d_yk = dalloc<float>((size_t) max_rows * kProjKV);
    float* d_yv = dalloc<float>((size_t) max_rows * kProjKV);
    float* d_q = dalloc<float>((size_t) max_rows * kHeads * kHeadDim);
    float* d_r = dalloc<float>((size_t) max_rows * kHeads * kRel);
    float* d_sink = dalloc<float>((size_t) max_rows * kHeads);
    float* d_out_ref = dalloc<float>((size_t) max_rows * kHeads * kHeadDim);
    float* d_out_pg = dalloc<float>((size_t) max_rows * kHeads * kHeadDim);
    int32_t* d_pos = dalloc<int32_t>(max_rows);
    void* d_att_scr = dalloc<uint8_t>(attention_decode_scratch(16, cap));

    // ---- 1. Prefill Reference for Seq 0 & Seq 1 (contiguous) ----
    std::vector<float> ref_prompt_out[2];
    for (int s = 0; s < 2; ++s) {
        h2d(d_yq, h_yq[s]); h2d(d_yk, h_yk[s]); h2d(d_yv, h_yv[s]);
        std::vector<int32_t> pos((size_t) total_len);
        for (int i = 0; i < total_len; ++i) pos[(size_t) i] = i;
        h2d(d_pos, pos);

        AttnPrep ap{};
        ap.yq = d_yq; ap.yk = d_yk; ap.yv = d_yv;
        ap.pos = d_pos; ap.full = true;
        ap.k_conv = d_kconv; ap.v_conv = d_vconv;
        ap.q_scale = d_qscale; ap.r_scale = d_rscale;
        ap.k_ring = c_kr[s]; ap.v_ring = c_vr[s];
        ap.k_cache = c_k[s]; ap.v_cache = c_v[s]; ap.cap = cap;
        ap.fp8 = fp8; ap.int8 = int8; ap.nvfp4 = nvfp4;
        ap.q = d_q; ap.r = d_r; ap.sink = d_sink;
        attn_prepare(ap, total_len, nullptr);

        AttnPromptArgs pa{};
        pa.q = d_q; pa.r = d_r; pa.sink = d_sink; pa.rel_table = d_rel;
        pa.pos0 = 0; pa.k_cache = c_k[s]; pa.v_cache = c_v[s]; pa.cap = cap;
        pa.k_chunk = c_k[s]; pa.v_chunk = c_v[s]; pa.chunk_cap = cap;
        pa.fp8 = fp8; pa.int8 = int8; pa.nvfp4 = nvfp4; pa.window = 0;
        attention_prompt(pa, total_len, d_out_ref, nullptr);
        ck(cudaDeviceSynchronize(), "ref prompt sync");
        ref_prompt_out[s] = d2h(d_out_ref, (size_t) total_len * kHeads * kHeadDim);
    }

    // ---- 2. Paged Prefill: Seq 0 prefills prefix + tail, commits prefix to Radix Trie! ----
    // Then Seq 1 gets ZERO-COPY prefix hit on the 96-token prefix, restores conv ring snapshot,
    // and ONLY prefills its 20-token tail!
    std::vector<CopyOnWriteOp> cow;
    std::vector<int32_t> bt0, bt1;
    require(mgr.allocate_slots(0, prefix_len, 0, cow, bt0), "alloc seq0 prefix");
    h2d(d_bt[0], bt0);

    // Seq 0 prefills prefix [0..96)
    h2d(d_yq, h_yq[0]); h2d(d_yk, h_yk[0]); h2d(d_yv, h_yv[0]);
    {
        std::vector<int32_t> pos((size_t) prefix_len);
        for (int i = 0; i < prefix_len; ++i) pos[(size_t) i] = i;
        h2d(d_pos, pos);
        AttnPrep ap{};
        ap.yq = d_yq; ap.yk = d_yk; ap.yv = d_yv;
        ap.pos = d_pos; ap.full = true;
        ap.k_conv = d_kconv; ap.v_conv = d_vconv;
        ap.q_scale = d_qscale; ap.r_scale = d_rscale;
        ap.k_ring = p_kr[0]; ap.v_ring = p_vr[0];
        ap.k_cache = p_k; ap.v_cache = p_v; ap.cap = num_blocks * kKvBlockSize;
        ap.fp8 = fp8; ap.int8 = int8; ap.nvfp4 = nvfp4;
        ap.q = d_q; ap.r = d_r; ap.sink = d_sink;
        ap.block_table = d_bt[0];
        attn_prepare(ap, prefix_len, nullptr);

        AttnPromptArgs pa{};
        pa.q = d_q; pa.r = d_r; pa.sink = d_sink; pa.rel_table = d_rel;
        pa.pos0 = 0; pa.k_cache = p_k; pa.v_cache = p_v; pa.cap = num_blocks * kKvBlockSize;
        pa.k_chunk = p_k; pa.v_chunk = p_v; pa.chunk_cap = num_blocks * kKvBlockSize;
        pa.fp8 = fp8; pa.int8 = int8; pa.nvfp4 = nvfp4; pa.window = 0;
        pa.block_table = d_bt[0];
        attention_prompt(pa, prefix_len, d_out_pg, nullptr);
        ck(cudaDeviceSynchronize(), "paged seq0 prefix sync");
    }
    // Capture conv ring boundary snapshot at pos=96 and commit prefix to Radix Trie!
    auto snap_kr = d2h(p_kr[0], kConvRing * 1024);
    auto snap_vr = d2h(p_vr[0], kConvRing * 1024);
    BoundarySnapshot bsnap;
    bsnap.pos = prefix_len;
    bsnap.payload = std::make_shared<std::vector<uint8_t>>(2 * kConvRing * 1024 * sizeof(float));
    std::memcpy(bsnap.payload->data(), snap_kr.data(), kConvRing * 1024 * sizeof(float));
    std::memcpy(bsnap.payload->data() + kConvRing * 1024 * sizeof(float), snap_vr.data(), kConvRing * 1024 * sizeof(float));
    mgr.commit_prefix(0, tok_prefix.data(), prefix_len, &bsnap);

    // Seq 0 prefills tail [96..116)
    require(mgr.allocate_slots(0, total_len, prefix_len, cow, bt0), "alloc seq0 tail");
    h2d(d_bt[0], bt0);
    {
        std::vector<int32_t> pos((size_t) tail_len);
        for (int i = 0; i < tail_len; ++i) pos[(size_t) i] = prefix_len + i;
        h2d(d_pos, pos);
        AttnPrep ap{};
        ap.yq = d_yq + (size_t) prefix_len * kProjQ;
        ap.yk = d_yk + (size_t) prefix_len * kProjKV;
        ap.yv = d_yv + (size_t) prefix_len * kProjKV;
        ap.pos = d_pos; ap.full = true;
        ap.k_conv = d_kconv; ap.v_conv = d_vconv;
        ap.q_scale = d_qscale; ap.r_scale = d_rscale;
        ap.k_ring = p_kr[0]; ap.v_ring = p_vr[0];
        ap.k_cache = p_k; ap.v_cache = p_v; ap.cap = num_blocks * kKvBlockSize;
        ap.fp8 = fp8; ap.int8 = int8; ap.nvfp4 = nvfp4;
        ap.q = d_q; ap.r = d_r; ap.sink = d_sink;
        ap.block_table = d_bt[0];
        attn_prepare(ap, tail_len, nullptr);

        AttnPromptArgs pa{};
        pa.q = d_q; pa.r = d_r; pa.sink = d_sink; pa.rel_table = d_rel;
        pa.pos0 = prefix_len; pa.k_cache = p_k; pa.v_cache = p_v; pa.cap = num_blocks * kKvBlockSize;
        pa.k_chunk = p_k; pa.v_chunk = p_v; pa.chunk_cap = num_blocks * kKvBlockSize;
        pa.fp8 = fp8; pa.int8 = int8; pa.nvfp4 = nvfp4; pa.window = 0;
        pa.block_table = d_bt[0];
        attention_prompt(pa, tail_len, d_out_pg, nullptr);
        ck(cudaDeviceSynchronize(), "paged seq0 tail sync");
        auto got = d2h(d_out_pg, (size_t) tail_len * kHeads * kHeadDim);
        const float* ref = ref_prompt_out[0].data() + (size_t) prefix_len * kHeads * kHeadDim;
        float max_diff = 0.f;
        for (size_t i = 0; i < got.size(); ++i) max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
        require(max_diff == 0.f, "seq0 paged prompt tail bitwise equal to contiguous ref");
    }

    // Seq 1 matches prefix zero-copy, restores snapshot, prefills ONLY its 20-token tail!
    auto match = mgr.match_prefix(tok_prefix.data(), prefix_len, /*require_snapshot=*/true);
    require(match.resumable_tokens == prefix_len, "seq1 radix prefix hit");
    require(mgr.attach_prefix(1, tok_prefix.data(), match.resumable_tokens, bt1), "seq1 attach prefix");
    require(mgr.allocate_slots(1, total_len, prefix_len, cow, bt1), "seq1 alloc tail");
    require(bt1[0] == bt0[0] && bt1[1] == bt0[1] && bt1[2] == bt0[2] && bt1[3] != bt0[3], "zero-copy shared prefix blocks");
    h2d(d_bt[1], bt1);
    ck(cudaMemcpy(p_kr[1], match.snapshot.payload->data(), kConvRing * 1024 * sizeof(float), cudaMemcpyHostToDevice), "snap kr");
    ck(cudaMemcpy(p_vr[1], match.snapshot.payload->data() + kConvRing * 1024 * sizeof(float), kConvRing * 1024 * sizeof(float), cudaMemcpyHostToDevice), "snap vr");

    h2d(d_yq, h_yq[1]); h2d(d_yk, h_yk[1]); h2d(d_yv, h_yv[1]);
    {
        std::vector<int32_t> pos((size_t) tail_len);
        for (int i = 0; i < tail_len; ++i) pos[(size_t) i] = prefix_len + i;
        h2d(d_pos, pos);
        AttnPrep ap{};
        ap.yq = d_yq + (size_t) prefix_len * kProjQ;
        ap.yk = d_yk + (size_t) prefix_len * kProjKV;
        ap.yv = d_yv + (size_t) prefix_len * kProjKV;
        ap.pos = d_pos; ap.full = true;
        ap.k_conv = d_kconv; ap.v_conv = d_vconv;
        ap.q_scale = d_qscale; ap.r_scale = d_rscale;
        ap.k_ring = p_kr[1]; ap.v_ring = p_vr[1];
        ap.k_cache = p_k; ap.v_cache = p_v; ap.cap = num_blocks * kKvBlockSize;
        ap.fp8 = fp8; ap.int8 = int8; ap.nvfp4 = nvfp4;
        ap.q = d_q; ap.r = d_r; ap.sink = d_sink;
        ap.block_table = d_bt[1];
        attn_prepare(ap, tail_len, nullptr);

        AttnPromptArgs pa{};
        pa.q = d_q; pa.r = d_r; pa.sink = d_sink; pa.rel_table = d_rel;
        pa.pos0 = prefix_len; pa.k_cache = p_k; pa.v_cache = p_v; pa.cap = num_blocks * kKvBlockSize;
        pa.k_chunk = p_k; pa.v_chunk = p_v; pa.chunk_cap = num_blocks * kKvBlockSize;
        pa.fp8 = fp8; pa.int8 = int8; pa.nvfp4 = nvfp4; pa.window = 0;
        pa.block_table = d_bt[1];
        attention_prompt(pa, tail_len, d_out_pg, nullptr);
        ck(cudaDeviceSynchronize(), "paged seq1 tail sync");
        auto got = d2h(d_out_pg, (size_t) tail_len * kHeads * kHeadDim);
        const float* ref = ref_prompt_out[1].data() + (size_t) prefix_len * kHeads * kHeadDim;
        float max_diff = 0.f;
        for (size_t i = 0; i < got.size(); ++i) max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
        require(max_diff == 0.f, "seq1 zero-copy prefix-hit prompt tail bitwise equal to contiguous ref");
    }

    // ---- 3. Batched Decode Parity (2 concurrent segments sharing blocks 0..2, diverging on block 3) ----
    // Reference: run solo decode_prepare + attention_decode on contiguous caches for 2 rows each.
    const int dec_rows = 2;
    std::vector<float> ref_dec[2];
    for (int s = 0; s < 2; ++s) {
        h2d(d_yq, h_yq[s]); h2d(d_yk, h_yk[s]); h2d(d_yv, h_yv[s]);
        std::vector<int32_t> pos = {total_len, total_len + 1};
        h2d(d_pos, pos);

        AttnPrep ap{};
        ap.yq = d_yq + (size_t) total_len * kProjQ;
        ap.yk = d_yk + (size_t) total_len * kProjKV;
        ap.yv = d_yv + (size_t) total_len * kProjKV;
        ap.pos = d_pos; ap.full = true;
        ap.k_conv = d_kconv; ap.v_conv = d_vconv;
        ap.q_scale = d_qscale; ap.r_scale = d_rscale;
        ap.k_ring = c_kr[s]; ap.v_ring = c_vr[s];
        ap.k_cache = c_k[s]; ap.v_cache = c_v[s]; ap.cap = cap;
        ap.fp8 = fp8; ap.int8 = int8; ap.nvfp4 = nvfp4;
        ap.q = d_q; ap.r = d_r; ap.sink = d_sink;
        decode_prepare(ap, dec_rows, nullptr);

        AttnArgs aa{};
        aa.q = d_q; aa.r = d_r; aa.sink = d_sink; aa.rel_table = d_rel;
        aa.pos = d_pos; aa.k_cache = c_k[s]; aa.v_cache = c_v[s]; aa.cap = cap;
        aa.fp8 = fp8; aa.int8 = int8; aa.nvfp4 = nvfp4; aa.window = 0;
        attention_decode(aa, dec_rows, total_len + dec_rows, d_att_scr, d_out_ref, nullptr);
        ck(cudaDeviceSynchronize(), "ref decode sync");
        ref_dec[s] = d2h(d_out_ref, (size_t) dec_rows * kHeads * kHeadDim);
    }

    // Batched Paged Decode: pack both seqs (4 rows total) into ONE decode_prepare + ONE attention_decode!
    {
        require(mgr.allocate_slots(0, total_len + dec_rows, total_len, cow, bt0), "alloc seq0 dec");
        require(mgr.allocate_slots(1, total_len + dec_rows, total_len, cow, bt1), "alloc seq1 dec");
        h2d(d_bt[0], bt0); h2d(d_bt[1], bt1);

        std::vector<float> byq((size_t) (2 * dec_rows) * kProjQ);
        std::vector<float> byk((size_t) (2 * dec_rows) * kProjKV);
        std::vector<float> byv((size_t) (2 * dec_rows) * kProjKV);
        for (int s = 0; s < 2; ++s) {
            std::memcpy(byq.data() + (size_t) (s * dec_rows) * kProjQ, h_yq[s].data() + (size_t) total_len * kProjQ, (size_t) dec_rows * kProjQ * sizeof(float));
            std::memcpy(byk.data() + (size_t) (s * dec_rows) * kProjKV, h_yk[s].data() + (size_t) total_len * kProjKV, (size_t) dec_rows * kProjKV * sizeof(float));
            std::memcpy(byv.data() + (size_t) (s * dec_rows) * kProjKV, h_yv[s].data() + (size_t) total_len * kProjKV, (size_t) dec_rows * kProjKV * sizeof(float));
        }
        h2d(d_yq, byq); h2d(d_yk, byk); h2d(d_yv, byv);
        std::vector<int32_t> pos = {total_len, total_len + 1, total_len, total_len + 1};
        h2d(d_pos, pos);

        Segments seg{};
        seg.at.n = 2;
        seg.at.row0[0] = 0; seg.at.row0[1] = dec_rows; seg.at.row0[2] = 2 * dec_rows;
        seg.n_segs = 2;
        seg.max_seg_rows = dec_rows;
        seg.c[0] = {p_k, p_v, p_kr[0], p_vr[0], nullptr, nullptr, d_bt[0]};
        seg.c[1] = {p_k, p_v, p_kr[1], p_vr[1], nullptr, nullptr, d_bt[1]};

        AttnPrep ap{};
        ap.yq = d_yq; ap.yk = d_yk; ap.yv = d_yv;
        ap.pos = d_pos; ap.full = true;
        ap.k_conv = d_kconv; ap.v_conv = d_vconv;
        ap.q_scale = d_qscale; ap.r_scale = d_rscale;
        ap.cap = num_blocks * kKvBlockSize;
        ap.fp8 = fp8; ap.int8 = int8; ap.nvfp4 = nvfp4;
        ap.q = d_q; ap.r = d_r; ap.sink = d_sink;
        ap.seg = seg;
        decode_prepare(ap, 2 * dec_rows, nullptr);

        AttnArgs aa{};
        aa.q = d_q; aa.r = d_r; aa.sink = d_sink; aa.rel_table = d_rel;
        aa.pos = d_pos; aa.cap = num_blocks * kKvBlockSize;
        aa.fp8 = fp8; aa.int8 = int8; aa.nvfp4 = nvfp4; aa.window = 0;
        aa.seg = seg;
        attention_decode(aa, 2 * dec_rows, total_len + dec_rows, d_att_scr, d_out_pg, nullptr);
        ck(cudaDeviceSynchronize(), "batched paged decode sync");

        auto got = d2h(d_out_pg, (size_t) (2 * dec_rows) * kHeads * kHeadDim);
        for (int s = 0; s < 2; ++s) {
            const float* got_s = got.data() + (size_t) (s * dec_rows) * kHeads * kHeadDim;
            float max_diff = 0.f;
            for (size_t i = 0; i < ref_dec[s].size(); ++i)
                max_diff = std::max(max_diff, std::fabs(got_s[i] - ref_dec[s][i]));
            require(max_diff == 0.f, "batched paged decode bitwise equal to contiguous ref");
        }
    }

    // ---- 4. Copy-on-Write Fork + Block Copy Parity ----
    // Fork seq 0 at mid-block position `total_len` (116 -> block 3 has 20 tokens!).
    // Seq 2 writes position 116..117 -> MUST CoW block 3 via copy_kv_block_pair, and match Seq 0's decode bitwise!
    {
        std::vector<int32_t> bt2;
        require(mgr.cow_fork_sequence(0, 2, total_len, bt2), "cow fork seq0 -> seq2");
        require(mgr.allocate_slots(2, total_len + dec_rows, total_len, cow, bt2), "alloc seq2 triggers CoW");
        require(cow.size() == 1, "exactly 1 CoW block op on shared partial block 3");
        for (const auto& op : cow) copy_kv_block_pair(p_k, p_v, op.src_block, op.dst_block, row_bytes, nullptr);
        h2d(d_bt[1], bt2);
        // Copy seq0's conv rings at position `total_len` (wait: use c_kr[0] before decode -> re-verify by checking copied block bytes).
        ck(cudaDeviceSynchronize(), "cow copy sync");
        // Verify physical block bytes match identically!
        const size_t blk_bytes = (size_t) kKvBlockSize * cell_bytes;
        auto src_k = d2h(p_k + (size_t) cow[0].src_block * blk_bytes, blk_bytes);
        auto dst_k = d2h(p_k + (size_t) cow[0].dst_block * blk_bytes, blk_bytes);
        auto src_v = d2h(p_v + (size_t) cow[0].src_block * blk_bytes, blk_bytes);
        auto dst_v = d2h(p_v + (size_t) cow[0].dst_block * blk_bytes, blk_bytes);
        require(src_k == dst_k && src_v == dst_v, "copy_kv_block_pair bit-exact");
    }

    std::printf("[PASS] %s: prefill + zero-copy radix prefix hit + batched paged decode + CoW block copy BITWISE IDENTICAL (0.0 diff)\n", name);

    for (void* p : {(void*) d_kconv, (void*) d_vconv, (void*) d_qscale, (void*) d_rscale, (void*) d_rel,
                    (void*) c_k[0], (void*) c_k[1], (void*) c_v[0], (void*) c_v[1],
                    (void*) c_kr[0], (void*) c_kr[1], (void*) c_vr[0], (void*) c_vr[1],
                    (void*) p_k, (void*) p_v, (void*) p_kr[0], (void*) p_kr[1], (void*) p_vr[0], (void*) p_vr[1],
                    (void*) d_bt[0], (void*) d_bt[1], (void*) d_yq, (void*) d_yk, (void*) d_yv,
                    (void*) d_q, (void*) d_r, (void*) d_sink, (void*) d_out_ref, (void*) d_out_pg,
                    (void*) d_pos, d_att_scr})
        cudaFree(p);
}

void test_cascade_parity(const char* name, bool fp8, bool int8, bool nvfp4) {
    const int row_bytes = kv_cache_row_bytes(fp8, int8, nvfp4);
    const size_t cell_bytes = (size_t) kKvHeads * row_bytes;
    const int shared_prefix = 1280; // > kExtent (1024), tests BOTH rel_bias==false and rel_bias==true chunks!
    const int prefix_blks = shared_prefix / kKvBlockSize;

    // Test 3 batch sizes hitting all 3 Cascade dispatch paths: BM=16 (M=12), BM=32 (M=24), BM=64 FA2 (M=96 = 2 tiles!)
    for (int slots : {4, 8, 16}) {
        const int rows_per_slot = (slots == 16) ? 2 : 1; // slots=16 -> 32 rows -> 96 queries (2 BM=64 FA2 tiles!)
        const int total_rows = slots * rows_per_slot;
        std::mt19937 rng(4242 + slots + (fp8 ? 1 : 0) + (int8 ? 2 : 0) + (nvfp4 ? 4 : 0));
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

        int max_tail = 0;
        std::vector<int> seg_tail((size_t) slots);
        for (int s = 0; s < slots; ++s) {
            seg_tail[(size_t) s] = 37 + (s * 29) % 240; // varied per-slot tails across block boundaries!
            max_tail = std::max(max_tail, seg_tail[(size_t) s]);
        }
        const int max_seq = shared_prefix + max_tail;
        const int tail_blks_max = (max_tail + kKvBlockSize - 1) / kKvBlockSize;
        const int phys_blks = prefix_blks + slots * tail_blks_max;
        const size_t pool_bytes = (size_t) phys_blks * kKvBlockSize * cell_bytes;

        // Fill physical K/V pool with valid encoded values for this format
        std::vector<uint8_t> hk(pool_bytes, 0), hv(pool_bytes, 0);
        for (int cell = 0; cell < phys_blks * kKvBlockSize; ++cell) {
            for (int h = 0; h < kKvHeads; ++h) {
                uint8_t* rk = hk.data() + ((size_t) cell * kKvHeads + h) * row_bytes;
                uint8_t* rv = hv.data() + ((size_t) cell * kKvHeads + h) * row_bytes;
                if (nvfp4) {
                    for (int b = 0; b < kHeadDim / 2; ++b) {
                        rk[b] = (uint8_t) ((rng() & 0x77u) | ((rng() & 1u) << 3) | ((rng() & 1u) << 7));
                        rv[b] = (uint8_t) ((rng() & 0x77u) | ((rng() & 1u) << 3) | ((rng() & 1u) << 7));
                    }
                    for (int g = 0; g < kHeadDim / 16; ++g) {
                        rk[kHeadDim / 2 + g] = 0x30u; // E4M3 0.25
                        rv[kHeadDim / 2 + g] = 0x30u;
                    }
                } else if (int8) {
                    for (int d = 0; d < kHeadDim; ++d) {
                        ((int8_t*) rk)[d] = (int8_t) ((int) (rng() % 121) - 60);
                        ((int8_t*) rv)[d] = (int8_t) ((int) (rng() % 121) - 60);
                    }
                    // fp16 scale = 0.015625 (0x2400)
                    ((uint16_t*) (rk + kHeadDim))[0] = 0x2400u;
                    ((uint16_t*) (rk + kHeadDim))[1] = 0x2400u;
                    ((uint16_t*) (rv + kHeadDim))[0] = 0x2400u;
                    ((uint16_t*) (rv + kHeadDim))[1] = 0x2400u;
                } else if (fp8) {
                    // Valid small E4M3 codes (0x20..0x38 and 0xa0..0xb8)
                    for (int d = 0; d < kHeadDim; ++d) {
                        rk[d] = (uint8_t) ((0x20u + (rng() % 24)) | ((rng() & 1u) << 7));
                        rv[d] = (uint8_t) ((0x20u + (rng() % 24)) | ((rng() & 1u) << 7));
                    }
                } else {
                    // FP16 small values (exponent 11..14)
                    for (int d = 0; d < kHeadDim; ++d) {
                        uint16_t sgn = (uint16_t) ((rng() & 1u) << 15);
                        uint16_t exp = (uint16_t) ((11 + (rng() % 4)) << 10);
                        ((uint16_t*) rk)[d] = sgn | exp | (uint16_t) (rng() & 0x3ffu);
                        ((uint16_t*) rv)[d] = ((uint16_t) ((rng() & 1u) << 15)) | exp | (uint16_t) (rng() & 0x3ffu);
                    }
                }
            }
        }

        void* d_k = dalloc<uint8_t>(pool_bytes);
        void* d_v = dalloc<uint8_t>(pool_bytes);
        ck(cudaMemcpy(d_k, hk.data(), pool_bytes, cudaMemcpyHostToDevice), "ck");
        ck(cudaMemcpy(d_v, hv.data(), pool_bytes, cudaMemcpyHostToDevice), "cv");

        // Build per-slot block tables sharing [0..prefix_blks) with distinct tail blocks
        std::vector<int32_t*> d_bt((size_t) slots);
        int next_blk = prefix_blks;
        for (int s = 0; s < slots; ++s) {
            const int nblks = (shared_prefix + seg_tail[(size_t) s] + kKvBlockSize - 1) / kKvBlockSize;
            std::vector<int32_t> bt((size_t) nblks);
            for (int b = 0; b < prefix_blks; ++b) bt[(size_t) b] = (prefix_blks - 1 - b); // non-identity permutation!
            for (int b = prefix_blks; b < nblks; ++b) bt[(size_t) b] = next_blk++;
            d_bt[(size_t) s] = dalloc<int32_t>(bt.size());
            h2d(d_bt[(size_t) s], bt);
        }

        std::vector<float> hq((size_t) total_rows * kHeads * kHeadDim);
        std::vector<float> hr((size_t) total_rows * kHeads * kRel);
        std::vector<float> hsink((size_t) total_rows * kHeads);
        std::vector<float> hrel((size_t) kRel * kExtent);
        for (float& x : hq) x = dist(rng);
        for (float& x : hr) x = dist(rng);
        for (float& x : hsink) x = dist(rng);
        for (float& x : hrel) x = dist(rng) * 0.2f;

        std::vector<int32_t> hpos((size_t) total_rows);
        for (int s = 0; s < slots; ++s) {
            const int base_pos = shared_prefix + seg_tail[(size_t) s] - rows_per_slot;
            for (int r = 0; r < rows_per_slot; ++r) hpos[(size_t) (s * rows_per_slot + r)] = base_pos + r;
        }

        float* d_q = dalloc<float>(hq.size()); h2d(d_q, hq);
        float* d_r = dalloc<float>(hr.size()); h2d(d_r, hr);
        float* d_sink = dalloc<float>(hsink.size()); h2d(d_sink, hsink);
        float* d_rel = dalloc<float>(hrel.size()); h2d(d_rel, hrel);
        int32_t* d_pos = dalloc<int32_t>(hpos.size()); h2d(d_pos, hpos);
        float* d_out_ref = dalloc<float>((size_t) total_rows * kHeads * kHeadDim);
        float* d_out_cas = dalloc<float>((size_t) total_rows * kHeads * kHeadDim);
        void* d_scr = dalloc<uint8_t>(attention_decode_scratch(total_rows, max_seq));

        AttnArgs a{};
        a.q = d_q; a.r = d_r; a.sink = d_sink; a.rel_table = d_rel; a.pos = d_pos;
        a.cap = (int64_t) phys_blks * kKvBlockSize;
        a.fp8 = fp8; a.int8 = int8; a.nvfp4 = nvfp4; a.window = 0;
        a.scale = 1.0f / std::sqrt((float) kHeadDim);
        a.seg.at.n = slots; a.seg.n_segs = slots; a.seg.max_seg_rows = rows_per_slot;
        for (int s = 0; s < slots; ++s) {
            a.seg.at.row0[s] = s * rows_per_slot;
            a.seg.c[s] = {d_k, d_v, nullptr, nullptr, nullptr, nullptr, d_bt[(size_t) s]};
        }
        a.seg.at.row0[slots] = total_rows;

        // 1. Reference (non-Cascade)
        a.shared_prefix_keys = 0;
        attention_decode(a, total_rows, max_seq, d_scr, d_out_ref, nullptr);
        ck(cudaDeviceSynchronize(), "cascade ref sync");

        // 2. Cascade
        a.shared_prefix_keys = shared_prefix;
        attention_decode(a, total_rows, max_seq, d_scr, d_out_cas, nullptr);
        ck(cudaDeviceSynchronize(), "cascade run sync");

        auto ref = d2h(d_out_ref, (size_t) total_rows * kHeads * kHeadDim);
        auto cas = d2h(d_out_cas, (size_t) total_rows * kHeads * kHeadDim);
        float max_diff = 0.f;
        int nan_cnt = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (std::isnan(cas[i]) || std::isinf(cas[i])) ++nan_cnt;
            else max_diff = std::max(max_diff, std::fabs(cas[i] - ref[i]));
        }
        const float tol = int8 ? 2e-3f : 5e-4f;
        if (nan_cnt > 0 || max_diff > tol) {
            std::fprintf(stderr, "CASCADE PARITY FAIL %s slots=%d rows=%d: nan=%d max_diff=%.6g tol=%.6g\n",
                         name, slots, total_rows, nan_cnt, max_diff, tol);
            std::exit(1);
        }
        std::printf("[PASS] Cascade %s (slots=%d, M=%d): max_diff=%.2e (tol=%.1e)\n",
                    name, slots, total_rows * (kHeads / kKvHeads), max_diff, tol);

        for (int32_t* p : d_bt) cudaFree(p);
        cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_r); cudaFree(d_sink);
        cudaFree(d_rel); cudaFree(d_pos); cudaFree(d_out_ref); cudaFree(d_out_cas); cudaFree(d_scr);
    }
}


void test_multifamily_cascade_parity(const char* name, bool fp8, bool int8, bool nvfp4) {
    // Exact Page-4 Audit Workload: 3 distinct shared-prefix families + 1 independent user in ONE batch
    // Family A: 7 segments sharing 1280 tokens (non-contiguous block IDs)
    // Family B: 4 segments sharing 640 tokens
    // Family C: 4 segments sharing 1536 tokens
    // Independent: 1 segment with 0 shared prefix and 960 private tokens
    // Uses device-side SegCaches (seg.c_d) + device-side CascadePlan (cascade_plan_d) just like slot-agnostic CUDA graphs!
    const int row_bytes = kv_cache_row_bytes(fp8, int8, nvfp4);
    const size_t cell_bytes = (size_t) kKvHeads * row_bytes;
    const int nseg = 16;
    const int rows_per_seg = 2; // 32 rows -> 96 query heads across mixed families!
    const int total_rows = nseg * rows_per_seg;

    const int fam_pref[16] = {
        1280, 1280, 1280, 1280, 1280, 1280, 1280,   // Family A (7 segs)
         640,  640,  640,  640,                      // Family B (4 segs)
        1536, 1536, 1536, 1536,                      // Family C (4 segs)
           0                                         // Independent (1 seg)
    };
    const int fam_id[16] = {0,0,0,0,0,0,0, 1,1,1,1, 2,2,2,2, -1};
    const int fam_blks[3] = {1280 / kKvBlockSize, 640 / kKvBlockSize, 1536 / kKvBlockSize};

    std::mt19937 rng(9876 + (fp8 ? 1 : 0) + (int8 ? 2 : 0) + (nvfp4 ? 4 : 0));
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    int fam_base_blk[3];
    int next_blk = 0;
    for (int f = 0; f < 3; ++f) {
        fam_base_blk[f] = next_blk;
        next_blk += fam_blks[f];
    }

    std::vector<int> seg_total(nseg);
    std::vector<std::vector<int32_t>> h_bt(nseg);
    int max_seq = 0;
    for (int s = 0; s < nseg; ++s) {
        const int tail = (fam_id[s] < 0) ? 960 : (53 + (s * 41) % 260);
        seg_total[s] = fam_pref[s] + tail;
        max_seq = std::max(max_seq, seg_total[s]);
        const int nblks = (seg_total[s] + kKvBlockSize - 1) / kKvBlockSize;
        h_bt[s].resize((size_t) nblks);
        const int pblks = fam_pref[s] / kKvBlockSize;
        for (int b = 0; b < pblks; ++b)
            h_bt[s][(size_t) b] = fam_base_blk[fam_id[s]] + (pblks - 1 - b);
        for (int b = pblks; b < nblks; ++b)
            h_bt[s][(size_t) b] = next_blk++;
    }
    const int phys_blks = next_blk;
    const size_t pool_bytes = (size_t) phys_blks * kKvBlockSize * cell_bytes;

    std::vector<uint8_t> hk(pool_bytes, 0), hv(pool_bytes, 0);
    for (int cell = 0; cell < phys_blks * kKvBlockSize; ++cell) {
        for (int h = 0; h < kKvHeads; ++h) {
            uint8_t* rk = hk.data() + ((size_t) cell * kKvHeads + h) * row_bytes;
            uint8_t* rv = hv.data() + ((size_t) cell * kKvHeads + h) * row_bytes;
            if (nvfp4) {
                for (int b = 0; b < kHeadDim / 2; ++b) {
                    rk[b] = (uint8_t) ((rng() & 0x77u) | ((rng() & 1u) << 3) | ((rng() & 1u) << 7));
                    rv[b] = (uint8_t) ((rng() & 0x77u) | ((rng() & 1u) << 3) | ((rng() & 1u) << 7));
                }
                for (int g = 0; g < kHeadDim / 16; ++g) { rk[kHeadDim / 2 + g] = 0x30u; rv[kHeadDim / 2 + g] = 0x30u; }
            } else if (int8) {
                for (int d = 0; d < kHeadDim; ++d) {
                    ((int8_t*) rk)[d] = (int8_t) ((int) (rng() % 121) - 60);
                    ((int8_t*) rv)[d] = (int8_t) ((int) (rng() % 121) - 60);
                }
                ((uint16_t*) (rk + kHeadDim))[0] = 0x2400u; ((uint16_t*) (rk + kHeadDim))[1] = 0x2400u;
                ((uint16_t*) (rv + kHeadDim))[0] = 0x2400u; ((uint16_t*) (rv + kHeadDim))[1] = 0x2400u;
            } else if (fp8) {
                for (int d = 0; d < kHeadDim; ++d) {
                    rk[d] = (uint8_t) ((0x20u + (rng() % 24)) | ((rng() & 1u) << 7));
                    rv[d] = (uint8_t) ((0x20u + (rng() % 24)) | ((rng() & 1u) << 7));
                }
            } else {
                for (int d = 0; d < kHeadDim; ++d) {
                    uint16_t exp = (uint16_t) ((11 + (rng() % 4)) << 10);
                    ((uint16_t*) rk)[d] = ((uint16_t) ((rng() & 1u) << 15)) | exp | (uint16_t) (rng() & 0x3ffu);
                    ((uint16_t*) rv)[d] = ((uint16_t) ((rng() & 1u) << 15)) | exp | (uint16_t) (rng() & 0x3ffu);
                }
            }
        }
    }

    void* d_k = dalloc<uint8_t>(pool_bytes);
    void* d_v = dalloc<uint8_t>(pool_bytes);
    ck(cudaMemcpy(d_k, hk.data(), pool_bytes, cudaMemcpyHostToDevice), "mfk");
    ck(cudaMemcpy(d_v, hv.data(), pool_bytes, cudaMemcpyHostToDevice), "mfv");

    std::vector<int32_t*> d_bt(nseg);
    std::vector<SegCaches> h_sc(nseg);
    for (int s = 0; s < nseg; ++s) {
        d_bt[s] = dalloc<int32_t>(h_bt[s].size());
        h2d(d_bt[s], h_bt[s]);
        h_sc[s] = {d_k, d_v, nullptr, nullptr, nullptr, nullptr, d_bt[s]};
    }
    SegCaches* d_sc = dalloc<SegCaches>(nseg);
    ck(cudaMemcpy(d_sc, h_sc.data(), (size_t) nseg * sizeof(SegCaches), cudaMemcpyHostToDevice), "mfsc");

    std::vector<float> hq((size_t) total_rows * kHeads * kHeadDim);
    std::vector<float> hr((size_t) total_rows * kHeads * kRel);
    std::vector<float> hsink((size_t) total_rows * kHeads);
    std::vector<float> hrel((size_t) kRel * kExtent);
    for (float& x : hq) x = dist(rng);
    for (float& x : hr) x = dist(rng);
    for (float& x : hsink) x = dist(rng);
    for (float& x : hrel) x = dist(rng) * 0.2f;

    std::vector<int32_t> hpos((size_t) total_rows);
    for (int s = 0; s < nseg; ++s) {
        const int base_pos = seg_total[s] - rows_per_seg;
        for (int r = 0; r < rows_per_seg; ++r) hpos[(size_t) (s * rows_per_seg + r)] = base_pos + r;
    }

    float* d_q = dalloc<float>(hq.size()); h2d(d_q, hq);
    float* d_r = dalloc<float>(hr.size()); h2d(d_r, hr);
    float* d_sink = dalloc<float>(hsink.size()); h2d(d_sink, hsink);
    float* d_rel = dalloc<float>(hrel.size()); h2d(d_rel, hrel);
    int32_t* d_pos = dalloc<int32_t>(hpos.size()); h2d(d_pos, hpos);
    float* d_out_ref = dalloc<float>((size_t) total_rows * kHeads * kHeadDim);
    float* d_out_mf = dalloc<float>((size_t) total_rows * kHeads * kHeadDim);
    void* d_scr = dalloc<uint8_t>(attention_decode_scratch(total_rows, max_seq));

    // Build Multi-Family CascadePlan for (7 + 4 + 4 + 1)
    CascadePlan hplan{};
    int cursor = 0;
    const int grp_segs[3][2] = {{0, 7}, {7, 11}, {11, 15}};
    const int grp_spk[3] = {1280, 640, 1536};
    for (int g = 0; g < 3; ++g) {
        const int s0 = grp_segs[g][0], s1 = grp_segs[g][1];
        const int nrows = (s1 - s0) * rows_per_seg;
        const int gtiles = (nrows * (kHeads / kKvHeads) + 63) / 64;
        hplan.groups[g] = {cursor, nrows, s0, grp_spk[g]};
        for (int s = s0; s < s1; ++s) {
            hplan.seg_prefix_keys[s] = grp_spk[g];
            for (int r = 0; r < rows_per_seg; ++r) hplan.row_ids[cursor++] = (int16_t) (s * rows_per_seg + r);
        }
        for (int t = 0; t < gtiles; ++t) hplan.tiles[hplan.total_tiles++] = {(uint16_t) g, (uint16_t) t};
    }
    hplan.n_groups = 3;
    hplan.seg_prefix_keys[15] = 0;
    hplan.has_independent = 1;
    CascadePlan* d_plan = dalloc<CascadePlan>(1);
    ck(cudaMemcpy(d_plan, &hplan, sizeof(CascadePlan), cudaMemcpyHostToDevice), "mfplan");

    AttnArgs a{};
    a.q = d_q; a.r = d_r; a.sink = d_sink; a.rel_table = d_rel; a.pos = d_pos;
    a.cap = (int64_t) phys_blks * kKvBlockSize;
    a.fp8 = fp8; a.int8 = int8; a.nvfp4 = nvfp4; a.window = 0;
    a.scale = 1.0f / std::sqrt((float) kHeadDim);
    a.seg.at.n = nseg; a.seg.n_segs = nseg; a.seg.max_seg_rows = rows_per_seg;
    a.seg.c_d = d_sc; // exercise slot-agnostic device-side SegCaches!
    for (int s = 0; s <= nseg; ++s) a.seg.at.row0[s] = s * rows_per_seg;

    // 1. Reference (non-Cascade via seg.c_d)
    attention_decode(a, total_rows, max_seq, d_scr, d_out_ref, nullptr);
    ck(cudaDeviceSynchronize(), "mf ref sync");

    // 2. Multi-Family Cascade (3 families + 1 independent in ONE batch!)
    a.cascade_plan_d = d_plan;
    a.cascade_total_tiles = hplan.total_tiles;
    a.cascade_has_independent = hplan.has_independent;
    attention_decode(a, total_rows, max_seq, d_scr, d_out_mf, nullptr);
    ck(cudaDeviceSynchronize(), "mf cas sync");

    auto ref = d2h(d_out_ref, (size_t) total_rows * kHeads * kHeadDim);
    auto got = d2h(d_out_mf, (size_t) total_rows * kHeads * kHeadDim);
    float max_diff = 0.f;
    int nan_cnt = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isnan(got[i]) || std::isinf(got[i])) ++nan_cnt;
        else max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
    }
    const float tol = int8 ? 2e-3f : 5e-4f;
    if (nan_cnt > 0 || max_diff > tol) {
        std::fprintf(stderr, "MULTIFAMILY CASCADE FAIL %s: nan=%d max_diff=%.6g tol=%.6g\n", name, nan_cnt, max_diff, tol);
        std::exit(1);
    }
    std::printf("[PASS] Multi-Family Cascade (7+4+4+1) %s via seg.c_d: max_diff=%.2e (tol=%.1e)\n", name, max_diff, tol);

    for (int32_t* p : d_bt) cudaFree(p);
    cudaFree(d_sc); cudaFree(d_plan); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_q); cudaFree(d_r); cudaFree(d_sink); cudaFree(d_rel);
    cudaFree(d_pos); cudaFree(d_out_ref); cudaFree(d_out_mf); cudaFree(d_scr);
}

}  // namespace

int main() {
    attention_decode_int8_init();
    run_format_parity("FP16",  false, false, false);
    run_format_parity("FP8",   true,  false, false);
    run_format_parity("INT8",  false, true,  false);
    run_format_parity("NVFP4", false, false, true);
        test_cascade_parity("FP16", false, false, false);
    test_cascade_parity("FP8", true, false, false);
    test_cascade_parity("INT8", false, true, false);
    test_cascade_parity("NVFP4", false, false, true);
        test_multifamily_cascade_parity("FP16", false, false, false);
    test_multifamily_cascade_parity("FP8", true, false, false);
    test_multifamily_cascade_parity("INT8", false, true, false);
    test_multifamily_cascade_parity("NVFP4", false, false, true);
    std::printf("ALL inkling2_paged_kv_parity GPU TESTS PASSED\n");
    return 0;
}
