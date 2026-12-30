// src/kernels/cuda/logprobs.cu - a pick's log probability and its row's likeliest tokens (see the header).
#include "basalt/kernels/logprobs.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kPart = 4 + 2 * kLogprobMaxTop;   // a chunk's scratch: max, (pad), exp sum (double), top ids, top values
constexpr int kMaxVocab = 1 << 20;              // the widest head the merge's shared memory holds

// the better of two (value, id) entries: the larger value, ties to the lower id
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
// ranked after (pv, pi): what the next argmax round may take
__device__ __forceinline__ bool after(float v, int i, float pv, int pi) { return v < pv || (v == pv && i > pi); }

// The block's best (value, id) of every thread's own `bv`/`bi`: within each warp, then across the warps through shared
// memory. Every thread gets the result.
__device__ void block_best(float& bv, int& bi, float* s_v, int* s_i, int tid) {
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    bv = s_v[0];
    bi = s_i[0];
    for (int w = 1; w < kWarps; ++w)
        if (better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; }
    __syncthreads();
}

// chunk `chunk` of row `row`: its max, the sum of exp(x - max) and its `top` likeliest entries (raw logits)
__device__ void chunk_stage(const float* __restrict__ logits, int n_vocab, int top, float* __restrict__ scratch, int chunk,
                            int row, int tid) {
    __shared__ float s_x[kLogprobChunk];
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_d[kWarps];
    const int i0 = chunk * kLogprobChunk;
    const int n = min(kLogprobChunk, n_vocab - i0);
    const float* src = logits + (size_t) row * (size_t) n_vocab + i0;
    float mx = -INFINITY;
    for (int i = tid; i < n; i += kThreads) { s_x[i] = src[i]; mx = fmaxf(mx, s_x[i]); }
    float bv = mx;
    int bi = 0;
    block_best(bv, bi, s_v, s_i, tid);   // (the max; the ids are not read)
    mx = bv;
    double sum = 0.0;
    if (isfinite(mx)) {
        for (int i = tid; i < n; i += kThreads) sum += (double) expf(s_x[i] - mx);
    } else if (mx > 0.0f) {
        for (int i = tid; i < n; i += kThreads) sum += s_x[i] == mx ? 1.0 : 0.0;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) s_d[tid >> 5] = sum;
    __syncthreads();
    float* part = scratch + ((size_t) row * row_logprobs_chunks(n_vocab) + chunk) * kPart;
    if (tid == 0) {
        double total = 0.0;
        for (int w = 0; w < kWarps; ++w) total += s_d[w];
        part[0] = mx;
        reinterpret_cast<double*>(part)[1] = total;
    }
    float pv = INFINITY;
    int pi = -1;
    for (int j = 0; j < top; ++j) {
        bv = -INFINITY;
        bi = 0x7fffffff;
        for (int i = tid; i < n; i += kThreads)
            if (after(s_x[i], i0 + i, pv, pi) && better(s_x[i], i0 + i, bv, bi)) { bv = s_x[i]; bi = i0 + i; }
        block_best(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            reinterpret_cast<int*>(part)[4 + j] = bi;
            part[4 + kLogprobMaxTop + j] = bv;
        }
        pv = bv;
        pi = bi;
    }
}

// row `row`: the chunks merged in order, then the top entries among their candidates
__device__ void merge_stage(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ picks, int top,
                            float* __restrict__ out, const float* __restrict__ scratch, int row, int tid) {
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_lse;
    __shared__ double s_inf_lp;
    __shared__ double s_c[(kMaxVocab + kLogprobChunk - 1) / kLogprobChunk];
    const int nc = row_logprobs_chunks(n_vocab);
    const float* parts = scratch + (size_t) row * nc * kPart;
    float* o = out + (size_t) row * kLogprobStride;
    float bv = -INFINITY;
    int bi = 0;
    for (int c = tid; c < nc; c += kThreads) bv = fmaxf(bv, parts[(size_t) c * kPart]);
    block_best(bv, bi, s_v, s_i, tid);   // (the max; the ids are not read)
    const float mx = bv;
    for (int c = tid; c < nc; c += kThreads) {   // each chunk's sum rescaled to the row's max, one thread a chunk
        const float cmx = parts[(size_t) c * kPart];
        const double csum = reinterpret_cast<const double*>(parts + (size_t) c * kPart)[1];
        if (isfinite(mx)) {
            s_c[c] = isfinite(cmx) ? csum * exp((double) cmx - (double) mx) : 0.0;
        } else if (mx > 0.0f) {
            s_c[c] = cmx == mx ? csum : 0.0;
        } else {
            s_c[c] = 0.0;
        }
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int c = 0; c < nc; ++c) sum += s_c[c];   // in chunk order
        const double lse = isfinite(mx) ? ((double) mx + log(sum)) : (mx > 0.0f ? (double) INFINITY : (double) -INFINITY);
        const double inf_lp = (mx > 0.0f && sum > 0.0) ? (sum > 1.0 ? -log(sum) : 0.0) : (double) -INFINITY;
        s_lse = lse;
        s_inf_lp = inf_lp;
        const int pick = picks[row];
        if (pick >= 0 && pick < n_vocab) {
            const float lp = logits[(size_t) row * n_vocab + pick];
            if (isfinite(mx)) o[0] = (float) ((double) lp - lse);
            else if (mx > 0.0f) o[0] = lp == mx ? (float) inf_lp : -INFINITY;
            else o[0] = -INFINITY;
        } else {
            o[0] = -INFINITY;
        }
        o[1] = (float) lse;
    }
    __syncthreads();
    const double lse = s_lse;
    const double inf_lp = s_inf_lp;
    const int nk = nc * top;   // candidates: `top` per chunk (a short last chunk pads with -inf)
    float pv = INFINITY;
    int pi = -1;
    for (int j = 0; j < top; ++j) {
        bv = -INFINITY;
        bi = 0x7fffffff;
        for (int k = tid; k < nk; k += kThreads) {
            const float* part = parts + (size_t) (k / top) * kPart;
            const int id = reinterpret_cast<const int*>(part)[4 + k % top];
            const float v = part[4 + kLogprobMaxTop + k % top];
            if (id < n_vocab && after(v, id, pv, pi) && better(v, id, bv, bi)) { bv = v; bi = id; }
        }
        block_best(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            const bool real = bi < n_vocab;
            reinterpret_cast<int*>(o)[2 + 2 * j] = real ? bi : -1;
            if (!real) {
                o[3 + 2 * j] = -INFINITY;
            } else if (isfinite(mx)) {
                o[3 + 2 * j] = (float) ((double) bv - lse);
            } else if (mx > 0.0f) {
                o[3 + 2 * j] = bv == mx ? (float) inf_lp : -INFINITY;
            } else {
                o[3 + 2 * j] = -INFINITY;
            }
        }
        pv = bv;
        pi = bi;
    }
}

__global__ void __launch_bounds__(kThreads) chunk_kernel(const float* __restrict__ logits, int n_vocab, int top,
                                                         float* __restrict__ scratch) {
    chunk_stage(logits, n_vocab, top, scratch, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

__global__ void __launch_bounds__(kThreads) merge_kernel(const float* __restrict__ logits, int n_vocab,
                                                         const int32_t* __restrict__ picks, int top,
                                                         float* __restrict__ out, const float* __restrict__ scratch) {
    merge_stage(logits, n_vocab, picks, top, out, scratch, (int) blockIdx.x, (int) threadIdx.x);
}

// Fused single-pass greedy argmax + exp-sum per 2048-float chunk using float4 LDG.128 directly in registers (no s_x!).
__global__ void __launch_bounds__(kThreads)
greedy_lp_chunk_kernel(const float* __restrict__ logits, int n_vocab, float* __restrict__ scratch) {
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_d[kWarps];
    const int chunk = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int i0 = chunk * kLogprobChunk;
    const int n = min(kLogprobChunk, n_vocab - i0);
    const float* src = logits + (size_t) row * (size_t) n_vocab + i0;

    float bv = -INFINITY;
    int bi = 0x7fffffff;
    double sum = 0.0;
    if (n == kLogprobChunk && (((uintptr_t) src) & 15) == 0) {
        // Fast path: 256 threads x 2 float4 = 2048 floats held in registers (zero smem roundtrip!).
        const int idx0 = tid * 4;
        const int idx1 = (tid + kThreads) * 4;
        const float4 v0 = *reinterpret_cast<const float4*>(src + idx0);
        const float4 v1 = *reinterpret_cast<const float4*>(src + idx1);
        auto upd = [&](float v, int id) {
            if (better(v, id, bv, bi)) { bv = v; bi = id; }
        };
        upd(v0.x, i0 + idx0);     upd(v0.y, i0 + idx0 + 1);
        upd(v0.z, i0 + idx0 + 2); upd(v0.w, i0 + idx0 + 3);
        upd(v1.x, i0 + idx1);     upd(v1.y, i0 + idx1 + 1);
        upd(v1.z, i0 + idx1 + 2); upd(v1.w, i0 + idx1 + 3);
        block_best(bv, bi, s_v, s_i, tid);
        const float mx = bv;
        if (isfinite(mx)) {
            sum = (double) expf(v0.x - mx) + (double) expf(v0.y - mx) + (double) expf(v0.z - mx) + (double) expf(v0.w - mx) +
                  (double) expf(v1.x - mx) + (double) expf(v1.y - mx) + (double) expf(v1.z - mx) + (double) expf(v1.w - mx);
        } else if (mx > 0.0f) {
            sum = (v0.x == mx ? 1.0 : 0.0) + (v0.y == mx ? 1.0 : 0.0) + (v0.z == mx ? 1.0 : 0.0) + (v0.w == mx ? 1.0 : 0.0) +
                  (v1.x == mx ? 1.0 : 0.0) + (v1.y == mx ? 1.0 : 0.0) + (v1.z == mx ? 1.0 : 0.0) + (v1.w == mx ? 1.0 : 0.0);
        }
    } else {
        __shared__ float s_x[kLogprobChunk];
        for (int i = tid; i < n; i += kThreads) {
            const float v = src[i];
            s_x[i] = v;
            if (better(v, i0 + i, bv, bi)) { bv = v; bi = i0 + i; }
        }
        block_best(bv, bi, s_v, s_i, tid);
        const float mx = bv;
        if (isfinite(mx)) {
            for (int i = tid; i < n; i += kThreads) sum += (double) expf(s_x[i] - mx);
        } else if (mx > 0.0f) {
            for (int i = tid; i < n; i += kThreads) sum += s_x[i] == mx ? 1.0 : 0.0;
        }
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) s_d[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        double total = 0.0;
        for (int w = 0; w < kWarps; ++w) total += s_d[w];
        float* part = scratch + ((size_t) row * row_logprobs_chunks(n_vocab) + chunk) * kPart;
        part[0] = bv;
        reinterpret_cast<int32_t*>(part)[1] = bi;
        reinterpret_cast<double*>(part)[1] = total;
    }
}

__global__ void __launch_bounds__(kThreads)
greedy_lp_merge_kernel(int n_vocab, int32_t* __restrict__ picks_out, float* __restrict__ out,
                       const float* __restrict__ scratch) {
    __shared__ float s_v[kWarps];
    __shared__ int s_i[kWarps];
    __shared__ double s_c[(kMaxVocab + kLogprobChunk - 1) / kLogprobChunk];
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int nc = row_logprobs_chunks(n_vocab);
    const float* parts = scratch + (size_t) row * nc * kPart;

    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int c = tid; c < nc; c += kThreads) {
        const float* p = parts + (size_t) c * kPart;
        const float cmx = p[0];
        const int cid = reinterpret_cast<const int32_t*>(p)[1];
        if (better(cmx, cid, bv, bi)) { bv = cmx; bi = cid; }
    }
    block_best(bv, bi, s_v, s_i, tid);
    const float mx = bv;
    for (int c = tid; c < nc; c += kThreads) {
        const float* p = parts + (size_t) c * kPart;
        const float cmx = p[0];
        const double csum = reinterpret_cast<const double*>(p)[1];
        if (isfinite(mx)) {
            s_c[c] = isfinite(cmx) ? csum * exp((double) cmx - (double) mx) : 0.0;
        } else if (mx > 0.0f) {
            s_c[c] = cmx == mx ? csum : 0.0;
        } else {
            s_c[c] = 0.0;
        }
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int c = 0; c < nc; ++c) sum += s_c[c];
        const double lse = isfinite(mx) ? ((double) mx + log(sum)) : (mx > 0.0f ? (double) INFINITY : (double) -INFINITY);
        const double inf_lp = (mx > 0.0f && sum > 0.0) ? (sum > 1.0 ? -log(sum) : 0.0) : (double) -INFINITY;
        picks_out[row] = bi < n_vocab ? bi : 0;
        float* o = out + (size_t) row * kLogprobStride;
        if (isfinite(mx)) o[0] = (float) (-log(sum));
        else if (mx > 0.0f) o[0] = (float) inf_lp;
        else o[0] = -INFINITY;
        o[1] = (float) lse;
    }
}

}  // namespace

void row_logprobs(const float* logits, int n_rows, int n_vocab, const int32_t* picks, int top, float* out, float* scratch,
                  void* stream) {
    if (n_rows <= 0 || n_vocab <= 0 || n_vocab > kMaxVocab) return;
    top = top < 0 ? 0 : top > kLogprobMaxTop ? kLogprobMaxTop : top;
    const cudaStream_t st = (cudaStream_t) stream;
    chunk_kernel<<<dim3((unsigned) row_logprobs_chunks(n_vocab), (unsigned) n_rows), kThreads, 0, st>>>(logits, n_vocab, top,
                                                                                                        scratch);
    merge_kernel<<<n_rows, kThreads, 0, st>>>(logits, n_vocab, picks, top, out, scratch);
}

void greedy_logprobs(const float* logits, int n_rows, int n_vocab, int32_t* picks_out, float* out, float* scratch,
                     void* stream) {
    if (n_rows <= 0 || n_vocab <= 0 || n_vocab > kMaxVocab) return;
    const cudaStream_t st = (cudaStream_t) stream;
    greedy_lp_chunk_kernel<<<dim3((unsigned) row_logprobs_chunks(n_vocab), (unsigned) n_rows), kThreads, 0, st>>>(
        logits, n_vocab, scratch);
    greedy_lp_merge_kernel<<<n_rows, kThreads, 0, st>>>(n_vocab, picks_out, out, scratch);
}

}  // namespace basalt::kernels
