// tests/models/inkling2/paged_kv_microbench.cpp - GPU microbenchmark measuring
// contiguous vs MAX-style Paged-KV batched decode attention latency & VRAM footprint
// across 1, 4, 8, 16, 32 concurrent slots sharing an 8K-token prefix on RTX Spark N1X.
#include "basalt/core/paged_kv_manager.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt::models::inkling2;
using namespace basalt::core;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", w, cudaGetErrorString(e));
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

void bench_concurrency(int slots, int prefix_len, int tail_len, bool int8) {
    const int seq_len = prefix_len + tail_len;
    const int row_bytes = kv_cache_row_bytes(false, int8, false);
    const size_t cell_bytes = (size_t) kKvHeads * (size_t) row_bytes;
    const int n_full_visits = 8;

    // 1. Contiguous KV VRAM (1 visit allocated here; multiply by 8 visits for full model VRAM)
    const size_t contig_one_visit_per_slot = 2ull * (size_t) seq_len * cell_bytes;
    const double contig_total_mib = (double) (contig_one_visit_per_slot * (size_t) slots * (size_t) n_full_visits) / 1048576.0;

    // 2. Paged KV with zero-copy shared prefix blocks (MAX-style Radix Trie!)
    const int prefix_blks = prefix_len / kKvBlockSize;
    const int tail_blks = (tail_len + kKvBlockSize - 1) / kKvBlockSize;
    const int paged_phys_blks = prefix_blks + slots * tail_blks;
    const size_t paged_one_visit_bytes = 2ull * (size_t) paged_phys_blks * kKvBlockSize * cell_bytes;
    const double paged_total_mib = (double) (paged_one_visit_bytes * (size_t) n_full_visits) / 1048576.0;

    // Allocate 1 visit's contiguous & paged K/V on GPU to measure exact kernel latency.
    std::vector<void*> ck_buf((size_t) slots), cv_buf((size_t) slots);
    for (int s = 0; s < slots; ++s) {
        ck_buf[(size_t) s] = dalloc<uint8_t>((size_t) seq_len * cell_bytes);
        cv_buf[(size_t) s] = dalloc<uint8_t>((size_t) seq_len * cell_bytes);
    }
    void* pk_buf = dalloc<uint8_t>((size_t) paged_phys_blks * kKvBlockSize * cell_bytes);
    void* pv_buf = dalloc<uint8_t>((size_t) paged_phys_blks * kKvBlockSize * cell_bytes);

    // Build real PagedKVCacheManager block tables with zero-copy shared prefix!
    PagedKvConfig cfg;
    cfg.block_size = kKvBlockSize;
    cfg.num_blocks = paged_phys_blks + 16;
    PagedKVCacheManager mgr(cfg);
    std::vector<int32_t> ptoks((size_t) prefix_len);
    for (int i = 0; i < prefix_len; ++i) ptoks[(size_t) i] = 100 + i;

    std::vector<int32_t*> d_bt((size_t) slots);
    std::vector<CopyOnWriteOp> cow;
    std::vector<int32_t> bt;
    mgr.allocate_slots(0, prefix_len, 0, cow, bt);
    mgr.commit_prefix(0, ptoks.data(), prefix_len);
    mgr.allocate_slots(0, seq_len, prefix_len, cow, bt);
    d_bt[0] = dalloc<int32_t>(bt.size());
    ck(cudaMemcpy(d_bt[0], bt.data(), bt.size() * 4, cudaMemcpyHostToDevice), "bt0");
    for (int s = 1; s < slots; ++s) {
        mgr.attach_prefix(s, ptoks.data(), prefix_len, bt);
        mgr.allocate_slots(s, seq_len, prefix_len, cow, bt);
        d_bt[(size_t) s] = dalloc<int32_t>(bt.size());
        ck(cudaMemcpy(d_bt[(size_t) s], bt.data(), bt.size() * 4, cudaMemcpyHostToDevice), "bts");
    }

    float* d_q = dalloc<float>((size_t) slots * kHeads * kHeadDim);
    float* d_r = dalloc<float>((size_t) slots * kHeads * kRel);
    float* d_sink = dalloc<float>((size_t) slots * kHeads);
    float* d_rel = dalloc<float>(kRel * kExtent);
    float* d_out = dalloc<float>((size_t) slots * kHeads * kHeadDim);
    int32_t* d_pos = dalloc<int32_t>(slots);
    std::vector<int32_t> h_pos((size_t) slots, seq_len - 1);
    ck(cudaMemcpy(d_pos, h_pos.data(), (size_t) slots * 4, cudaMemcpyHostToDevice), "pos");
    void* d_scr = dalloc<uint8_t>(attention_decode_scratch(slots, seq_len));

    auto make_args = [&](bool paged) {
        AttnArgs a{};
        a.q = d_q; a.r = d_r; a.sink = d_sink; a.rel_table = d_rel; a.pos = d_pos;
        a.cap = paged ? (int64_t) paged_phys_blks * kKvBlockSize : seq_len;
        a.int8 = int8; a.window = 0;
        if (slots == 1) {
            a.k_cache = paged ? pk_buf : ck_buf[0];
            a.v_cache = paged ? pv_buf : cv_buf[0];
            a.block_table = paged ? d_bt[0] : nullptr;
        } else {
            a.seg.at.n = slots;
            a.seg.n_segs = slots;
            a.seg.max_seg_rows = 1;
            for (int s = 0; s < slots; ++s) {
                a.seg.at.row0[s] = s;
                a.seg.c[s] = {paged ? pk_buf : ck_buf[(size_t) s],
                              paged ? pv_buf : cv_buf[(size_t) s],
                              nullptr, nullptr, nullptr, nullptr,
                              paged ? d_bt[(size_t) s] : nullptr};
            }
            a.seg.at.row0[slots] = slots;
        }
        return a;
    };

    const AttnArgs a_contig = make_args(false);
    const AttnArgs a_paged = make_args(true);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    auto time_kernel = [&](const AttnArgs& a) {
        for (int i = 0; i < 10; ++i) attention_decode(a, slots, seq_len, d_scr, d_out, nullptr);
        ck(cudaDeviceSynchronize(), "warmup");
        const int iters = 100;
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) attention_decode(a, slots, seq_len, d_scr, d_out, nullptr);
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        return ms / iters;
    };

    const float contig_ms = time_kernel(a_contig);
    const float paged_ms = time_kernel(a_paged);
    const double vram_saved_pct = 100.0 * (1.0 - paged_total_mib / contig_total_mib);
    const double speedup = contig_ms / paged_ms;

    std::printf("| %2d slots | %7.1f MiB | %7.1f MiB (%5.1f%% saved) | %6.3f ms | %6.3f ms | %5.2fx |\n",
                slots, contig_total_mib, paged_total_mib, vram_saved_pct, contig_ms, paged_ms, speedup);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    for (int s = 0; s < slots; ++s) { cudaFree(ck_buf[(size_t) s]); cudaFree(cv_buf[(size_t) s]); cudaFree(d_bt[(size_t) s]); }
    cudaFree(pk_buf); cudaFree(pv_buf);
    cudaFree(d_q); cudaFree(d_r); cudaFree(d_sink); cudaFree(d_rel); cudaFree(d_out); cudaFree(d_pos); cudaFree(d_scr);
}

}  // namespace

int main() {
    attention_decode_int8_init();
    std::printf("Inkling-2-Mini Full-Attention Decode Microbenchmark (INT8 KV, 8192 shared prefix + 256 unique tail, RTX Spark N1X sm_121)\n");
    std::printf("| Concurrency | Contig 8-visit VRAM | Paged 8-visit VRAM (Zero-Copy) | Contig Latency | Paged Latency | Speedup |\n");
    std::printf("|---:|---:|---:|---:|---:|---:|\n");
    for (int slots : {1, 4, 8, 16, 32}) bench_concurrency(slots, 8192, 256, /*int8=*/true);
    return 0;
}
