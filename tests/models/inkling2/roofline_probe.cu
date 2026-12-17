// roofline_probe.cu - Measures RTX Spark N1X (sm_121) hardware specs, real DRAM & L2 bandwidth,
// FP32 & FP16 Tensor-Core compute throughput, and achieved BW/TFLOPS of Inkling-2 Paged-KV attention kernels.
#include "basalt/core/paged_kv_manager.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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

__global__ void stream_read_kernel(const float4* __restrict__ src, float* __restrict__ sink, size_t n4) {
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t) gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (size_t i = idx; i < n4; i += stride) {
        float4 v = __ldg(src + i);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (acc.x + acc.y + acc.z + acc.w == 123456789.f) sink[0] = acc.x;
}

__global__ void stream_copy_kernel(float4* __restrict__ dst, const float4* __restrict__ src, size_t n4) {
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) dst[i] = src[i];
}

__global__ void l2_read_kernel(const float4* __restrict__ src, float* __restrict__ sink, size_t n4, int reps) {
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t) gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < reps; ++r) {
        for (size_t i = idx; i < n4; i += stride) {
            float4 v = src[i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    if (acc.x + acc.y + acc.z + acc.w == 123456789.f) sink[0] = acc.x;
}

__global__ void fp32_fma_bench(float* __restrict__ out, int iters) {
    float a0 = 1.0001f + threadIdx.x * 1e-5f, a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
    float a4 = 1.0005f, a5 = 1.0006f, a6 = 1.0007f, a7 = 1.0008f;
    float b = 0.9999f, c = 0.0001f;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
        a4 = fmaf(a4, b, c); a5 = fmaf(a5, b, c); a6 = fmaf(a6, b, c); a7 = fmaf(a7, b, c);
    }
    if (a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 == 9999999.f) out[blockIdx.x] = a0;
}

__global__ void fp16_tc_bench(float* __restrict__ out, int iters) {
    unsigned a0 = 0x3c003c00u, a1 = 0x3c003c00u, a2 = 0x3c003c00u, a3 = 0x3c003c00u;
    unsigned b0 = 0x38003800u, b1 = 0x38003800u;
    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
    float d2[4] = {0.f, 0.f, 0.f, 0.f};
    float d3[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < iters; ++i) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d2[0]), "+f"(d2[1]), "+f"(d2[2]), "+f"(d2[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d3[0]), "+f"(d3[1]), "+f"(d3[2]), "+f"(d3[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (d0[0] + d1[0] + d2[0] + d3[0] == 123456789.f) out[blockIdx.x] = d0[0];
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16)), "cudaMalloc");
    ck(cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16)), "cudaMemset");
    return p;
}

void bench_attn_roofline(const char* fmt_name, bool fp8, bool int8, bool nvfp4,
                         double peak_dram_gbs, double peak_tc_tflops) {
    const int prefix_len = 8192, tail_len = 256, seq_len = prefix_len + tail_len;
    const int row_bytes = kv_cache_row_bytes(fp8, int8, nvfp4);
    const size_t cell_bytes = (size_t) kKvHeads * (size_t) row_bytes;

    std::printf("\n--- Paged-KV Decode Attention Roofline [%s, %d B/head, %.1f KiB/tok (1 visit = %.2f KiB/tok)] ---\n",
                fmt_name, row_bytes, (double) (8 * 2 * cell_bytes) / 1024.0, (double) (2 * cell_bytes) / 1024.0);
    std::printf("| Slots | Latency | Logical KV Read | Physical KV Footprint | Effective BW | Physical DRAM BW | Compute (TFLOPS) | AI (FLOP/B) | Regime |\n");
    std::printf("|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    for (int slots : {1, 4, 8, 16, 32}) {
        const int prefix_blks = prefix_len / kKvBlockSize;
        const int tail_blks = (tail_len + kKvBlockSize - 1) / kKvBlockSize;
        const int phys_blks = prefix_blks + slots * tail_blks;

        void* pk = dalloc<uint8_t>((size_t) phys_blks * kKvBlockSize * cell_bytes);
        void* pv = dalloc<uint8_t>((size_t) phys_blks * kKvBlockSize * cell_bytes);

        PagedKvConfig cfg;
        cfg.block_size = kKvBlockSize;
        cfg.num_blocks = phys_blks + 16;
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

        AttnArgs a{};
        a.q = d_q; a.r = d_r; a.sink = d_sink; a.rel_table = d_rel; a.pos = d_pos;
        a.cap = (int64_t) phys_blks * kKvBlockSize;
        a.fp8 = fp8; a.int8 = int8; a.nvfp4 = nvfp4; a.window = 0;
        if (slots == 1) {
            a.k_cache = pk; a.v_cache = pv; a.block_table = d_bt[0];
        } else {
            a.seg.at.n = slots; a.seg.n_segs = slots; a.seg.max_seg_rows = 1;
            for (int s = 0; s < slots; ++s) {
                a.seg.at.row0[s] = s;
                a.seg.c[s] = {pk, pv, nullptr, nullptr, nullptr, nullptr, d_bt[(size_t) s]};
            }
            a.seg.at.row0[slots] = slots;
            a.shared_prefix_keys = prefix_len;
        }

        for (int i = 0; i < 10; ++i) attention_decode(a, slots, seq_len, d_scr, d_out, nullptr);
        ck(cudaDeviceSynchronize(), "warmup");
        const int iters = 100;
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) attention_decode(a, slots, seq_len, d_scr, d_out, nullptr);
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        const double sec = (ms / iters) * 1e-3;

        // Logical KV bytes read across all slots (1 visit): slots * seq_len * 2 * cell_bytes
        const double logical_bytes = (double) slots * (double) seq_len * 2.0 * (double) cell_bytes;
        // Unique physical KV bytes touched in VRAM (1 visit): phys_blks * 32 * 2 * cell_bytes
        const double phys_bytes = (double) phys_blks * (double) kKvBlockSize * 2.0 * (double) cell_bytes;
        // FLOPs for GQA attention: 2 (QK + PV) * 2 (FMA) * slots * kHeads * seq_len * kHeadDim
        const double flops = 4.0 * (double) slots * (double) kHeads * (double) seq_len * (double) kHeadDim;

        const double eff_gbs = (logical_bytes / sec) / 1e9;
        const double phys_gbs = (phys_bytes / sec) / 1e9;
        const double tflops = (flops / sec) / 1e12;
        const double ai_phys = flops / phys_bytes;
        const double ridge = (peak_tc_tflops * 1e12) / (peak_dram_gbs * 1e9);
        const char* regime = (eff_gbs > peak_dram_gbs * 0.95) ? "L2-amplified BW"
                           : (ai_phys >= ridge) ? "Compute-bound" : "DRAM/BW-bound";

        std::printf("| %5d | %6.3f ms | %6.1f MiB | %6.1f MiB | %6.1f GB/s | %6.1f GB/s | %6.2f TFLOPS | %5.1f | %s |\n",
                    slots, ms / iters, logical_bytes / 1048576.0, phys_bytes / 1048576.0,
                    eff_gbs, phys_gbs, tflops, ai_phys, regime);

        for (int s = 0; s < slots; ++s) cudaFree(d_bt[(size_t) s]);
        cudaFree(pk); cudaFree(pv); cudaFree(d_q); cudaFree(d_r); cudaFree(d_sink);
        cudaFree(d_rel); cudaFree(d_out); cudaFree(d_pos); cudaFree(d_scr);
    }

    // Also measure prefill (attention_prompt) compute throughput at 4096 rows!
    {
        const int rows = 4096;
        const int blks = rows / kKvBlockSize;
        void* pk = dalloc<uint8_t>((size_t) blks * kKvBlockSize * cell_bytes);
        void* pv = dalloc<uint8_t>((size_t) blks * kKvBlockSize * cell_bytes);
        std::vector<int32_t> hbt((size_t) blks);
        for (int i = 0; i < blks; ++i) hbt[(size_t) i] = i;
        int32_t* dbt = dalloc<int32_t>(blks);
        ck(cudaMemcpy(dbt, hbt.data(), (size_t) blks * 4, cudaMemcpyHostToDevice), "pbt");
        float* d_q = dalloc<float>((size_t) rows * kHeads * kHeadDim);
        float* d_r = dalloc<float>((size_t) rows * kHeads * kRel);
        float* d_sink = dalloc<float>((size_t) rows * kHeads);
        float* d_rel = dalloc<float>(kRel * kExtent);
        float* d_out = dalloc<float>((size_t) rows * kHeads * kHeadDim);

        AttnPromptArgs pa{};
        pa.q = d_q; pa.r = d_r; pa.sink = d_sink; pa.rel_table = d_rel;
        pa.pos0 = 0; pa.k_cache = pk; pa.v_cache = pv; pa.cap = rows;
        pa.k_chunk = pk; pa.v_chunk = pv; pa.chunk_cap = rows;
        pa.fp8 = fp8; pa.int8 = int8; pa.nvfp4 = nvfp4; pa.window = 0;
        pa.block_table = dbt;

        for (int i = 0; i < 3; ++i) attention_prompt(pa, rows, d_out, nullptr);
        ck(cudaDeviceSynchronize(), "pwarm");
        const int iters = 20;
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) attention_prompt(pa, rows, d_out, nullptr);
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "psync");
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        const double sec = (ms / iters) * 1e-3;
        // Causal attention FLOPs: 0.5 * 4 * kHeads * rows * rows * kHeadDim
        const double flops = 2.0 * (double) kHeads * (double) rows * (double) rows * (double) kHeadDim;
        std::printf("  [Prefill 4096 causal paged attn_prompt (%s)]: %.3f ms -> %.2f TFLOPS (%.1f%% of FP16 TC peak)\n",
                    fmt_name, ms / iters, (flops / sec) / 1e12, 100.0 * ((flops / sec) / 1e12) / peak_tc_tflops);

        cudaFree(pk); cudaFree(pv); cudaFree(dbt); cudaFree(d_q); cudaFree(d_r);
        cudaFree(d_sink); cudaFree(d_rel); cudaFree(d_out);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "prop");
    int mem_clk_khz = 0, gpu_clk_khz = 0;
    cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&gpu_clk_khz, cudaDevAttrClockRate, 0);
    const double theo_bw = 2.0 * (double) mem_clk_khz * 1e3 * ((double) prop.memoryBusWidth / 8.0) / 1e9;

    std::printf("=== GPU Hardware Specs ===\n");
    std::printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::printf("SMs: %d | GPU Clock: %.0f MHz | L2 Cache: %.1f MiB | Bus Width: %d-bit | Mem Clock: %.0f MHz\n",
                prop.multiProcessorCount, gpu_clk_khz / 1e3, prop.l2CacheSize / 1048576.0,
                prop.memoryBusWidth, mem_clk_khz / 1e3);
    std::printf("Theoretical DRAM BW (from clock*bus): %.1f GB/s\n", theo_bw);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    // 1. Measure real DRAM Read & Copy Bandwidth (256 MiB >> L2 cache)
    const size_t n4 = (256ull << 20) / sizeof(float4);
    float4* d_a = dalloc<float4>(n4);
    float4* d_b = dalloc<float4>(n4);
    float* d_sink = dalloc<float>(128);
    const int grid_bw = prop.multiProcessorCount * 8;

    stream_read_kernel<<<grid_bw, 256>>>(d_a, d_sink, n4);
    ck(cudaDeviceSynchronize(), "bw warm");
    cudaEventRecord(e0);
    for (int i = 0; i < 30; ++i) stream_read_kernel<<<grid_bw, 256>>>(d_a, d_sink, n4);
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "bw read");
    float ms_read = 0.f; cudaEventElapsedTime(&ms_read, e0, e1);
    const double dram_read_gbs = (30.0 * (double) (256ull << 20) / (ms_read * 1e-3)) / 1e9;

    stream_copy_kernel<<<grid_bw, 256>>>(d_b, d_a, n4);
    ck(cudaDeviceSynchronize(), "copy warm");
    cudaEventRecord(e0);
    for (int i = 0; i < 30; ++i) stream_copy_kernel<<<grid_bw, 256>>>(d_b, d_a, n4);
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "bw copy");
    float ms_copy = 0.f; cudaEventElapsedTime(&ms_copy, e0, e1);
    const double dram_copy_gbs = (30.0 * 2.0 * (double) (256ull << 20) / (ms_copy * 1e-3)) / 1e9;

    // 2. Measure L2 Cache Bandwidth (4 MiB buffer, fits comfortably inside L2)
    const size_t l2_n4 = (4ull << 20) / sizeof(float4);
    l2_read_kernel<<<grid_bw, 256>>>(d_a, d_sink, l2_n4, 16);
    ck(cudaDeviceSynchronize(), "l2 warm");
    cudaEventRecord(e0);
    l2_read_kernel<<<grid_bw, 256>>>(d_a, d_sink, l2_n4, 200);
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "l2 read");
    float ms_l2 = 0.f; cudaEventElapsedTime(&ms_l2, e0, e1);
    const double l2_gbs = (200.0 * (double) (4ull << 20) / (ms_l2 * 1e-3)) / 1e9;

    // 3. Measure FP32 FMA Peak Compute (TFLOPS)
    const int grid_c = prop.multiProcessorCount * 16;
    const int iters_fp32 = 10000;
    fp32_fma_bench<<<grid_c, 256>>>(d_sink, 100);
    ck(cudaDeviceSynchronize(), "fp32 warm");
    cudaEventRecord(e0);
    fp32_fma_bench<<<grid_c, 256>>>(d_sink, iters_fp32);
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "fp32");
    float ms_fp32 = 0.f; cudaEventElapsedTime(&ms_fp32, e0, e1);
    const double fp32_tflops = ((double) grid_c * 256.0 * (double) iters_fp32 * 8.0 * 2.0 / (ms_fp32 * 1e-3)) / 1e12;

    // 4. Measure FP16 Tensor-Core MMA Peak Compute (TFLOPS) - exact m16n8k16 f32.f16.f16.f32 instruction!
    // Each m16n8k16 warp instruction = 2 * 16 * 8 * 16 = 4096 FLOPs per warp!
    const int iters_tc = 20000;
    const int warps_total = grid_c * 8;  // 256 threads = 8 warps/block
    fp16_tc_bench<<<grid_c, 256>>>(d_sink, 100);
    ck(cudaDeviceSynchronize(), "tc warm");
    cudaEventRecord(e0);
    fp16_tc_bench<<<grid_c, 256>>>(d_sink, iters_tc);
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "tc");
    float ms_tc = 0.f; cudaEventElapsedTime(&ms_tc, e0, e1);
    const double tc_tflops = ((double) warps_total * (double) iters_tc * 4.0 * 4096.0 / (ms_tc * 1e-3)) / 1e12;

    const double peak_bw = std::max(dram_read_gbs, dram_copy_gbs);
    std::printf("\n=== Measured Hardware Roofline ===\n");
    std::printf("DRAM Read BW:          %7.1f GB/s\n", dram_read_gbs);
    std::printf("DRAM Copy BW:          %7.1f GB/s\n", dram_copy_gbs);
    std::printf("L2 Cache Read BW:      %7.1f GB/s (%.1fx DRAM)\n", l2_gbs, l2_gbs / peak_bw);
    std::printf("FP32 FMA Compute:      %7.2f TFLOPS (ridge point: %.1f FLOP/B)\n", fp32_tflops, (fp32_tflops * 1e3) / peak_bw);
    std::printf("FP16 TC (FP32 acc):    %7.2f TFLOPS (ridge point: %.1f FLOP/B)\n", tc_tflops, (tc_tflops * 1e3) / peak_bw);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_sink);
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    // 5. Measure our Paged-KV attention kernels against the hardware roofline!
    attention_decode_int8_init();
    bench_attn_roofline("INT8",  false, true,  false, peak_bw, tc_tflops);
    bench_attn_roofline("FP8",   true,  false, false, peak_bw, tc_tflops);
    bench_attn_roofline("NVFP4", false, false, true,  peak_bw, tc_tflops);
    return 0;
}
