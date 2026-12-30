// src/pybind_module.cpp - Native Python extension `_cspeed_metal` exposing
// Modular MAX PagedKVCacheManager, Multi-Family CascadePlanner, and Apple M5 Metal 4 GPU kernels
// with zero-copy unified memory NumPy array interop!
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cspeed_metal/cascade_planner.hpp"
#include "cspeed_metal/inkling2_engine.hpp"
#include "cspeed_metal/metal_runtime.hpp"
#include "cspeed_metal/paged_kv_manager.hpp"

#include <cstring>
#include <memory>

namespace py = pybind11;
using namespace cspeed_metal;

namespace {

/// Python-managed handle to an Apple Silicon Zero-Copy Unified Memory MTLBuffer.
struct PyUnifiedBuffer {
    std::shared_ptr<MetalRuntime> rt;
    UnifiedBuffer buf;

    PyUnifiedBuffer(std::shared_ptr<MetalRuntime> r, size_t nbytes)
        : rt(std::move(r)), buf(rt->alloc_unified(nbytes)) {}

    ~PyUnifiedBuffer() {
        if (rt && buf.id > 0) rt->free_unified(buf);
    }

    PyUnifiedBuffer(const PyUnifiedBuffer&) = delete;
    PyUnifiedBuffer& operator=(const PyUnifiedBuffer&) = delete;

    // Zero-copy NumPy view directly over the shared Metal Unified Memory pointer!
    py::array as_numpy(const std::string& dtype_str, const std::vector<py::ssize_t>& shape) {
        py::dtype dt(dtype_str);
        return py::array(dt, shape, buf.ptr, py::cast(this, py::return_value_policy::reference));
    }

    void copy_from(py::buffer src) {
        py::buffer_info info = src.request();
        const size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
        if (nbytes > buf.bytes) {
            throw std::runtime_error("copy_from: source buffer (" + std::to_string(nbytes) +
                                     " B) exceeds unified buffer (" + std::to_string(buf.bytes) + " B)");
        }
        std::memcpy(buf.ptr, info.ptr, nbytes);
    }

    py::bytes to_bytes(size_t nbytes = 0) const {
        size_t n = (nbytes == 0 || nbytes > buf.bytes) ? buf.bytes : nbytes;
        return py::bytes(static_cast<const char*>(buf.ptr), n);
    }
};

}  // namespace

PYBIND11_MODULE(_cspeed_metal, m) {
    m.doc() = "cspeed-metal: Apple M5 Metal 4 + Modular MAX Paged-KV + Multi-Family Cascade Attention Engine";

    py::enum_<KvFormat>(m, "KvFormat")
        .value("FP16", KvFormat::FP16)
        .value("INT8", KvFormat::INT8)
        .value("NVFP4", KvFormat::NVFP4)
        .export_values();

    py::enum_<PagedEvictionPolicy>(m, "PagedEvictionPolicy")
        .value("LRU", PagedEvictionPolicy::Lru)
        .value("LFU", PagedEvictionPolicy::Lfu)
        .export_values();

    m.def("kv_row_bytes", &kv_row_bytes, py::arg("fmt"), py::arg("head_dim"));

    py::class_<PagedKvConfig>(m, "PagedKvConfig")
        .def(py::init<>())
        .def_readwrite("block_size", &PagedKvConfig::block_size)
        .def_readwrite("num_blocks", &PagedKvConfig::num_blocks)
        .def_readwrite("eviction", &PagedKvConfig::eviction)
        .def_readwrite("enable_prefix_cache", &PagedKvConfig::enable_prefix_cache)
        .def_readwrite("enable_cow", &PagedKvConfig::enable_cow)
        .def_readwrite("max_snapshot_bytes", &PagedKvConfig::max_snapshot_bytes);

    py::class_<CopyOnWriteOp>(m, "CopyOnWriteOp")
        .def_readonly("src_block", &CopyOnWriteOp::src_block)
        .def_readonly("dst_block", &CopyOnWriteOp::dst_block);

    py::class_<PrefixMatch>(m, "PrefixMatch")
        .def_readonly("matched_tokens", &PrefixMatch::matched_tokens)
        .def_readonly("resumable_tokens", &PrefixMatch::resumable_tokens)
        .def_readonly("matched_node_id", &PrefixMatch::matched_node_id)
        .def_readonly("resumable_node_id", &PrefixMatch::resumable_node_id)
        .def_readonly("block_ids", &PrefixMatch::block_ids)
        .def_property_readonly("snapshot_bytes", [](const PrefixMatch& pm) -> py::object {
            if (!pm.snapshot.payload) return py::none();
            return py::bytes(reinterpret_cast<const char*>(pm.snapshot.payload->data()),
                             pm.snapshot.payload->size());
        });

    py::class_<PagedKvStats>(m, "PagedKvStats")
        .def_readonly("total_blocks", &PagedKvStats::total_blocks)
        .def_readonly("free_blocks", &PagedKvStats::free_blocks)
        .def_readonly("active_blocks", &PagedKvStats::active_blocks)
        .def_readonly("cached_blocks", &PagedKvStats::cached_blocks)
        .def_readonly("radix_nodes", &PagedKvStats::radix_nodes)
        .def_readonly("evictable_leaves", &PagedKvStats::evictable_leaves)
        .def_readonly("active_sequences", &PagedKvStats::active_sequences)
        .def_readonly("boundary_snapshots", &PagedKvStats::boundary_snapshots)
        .def_readonly("snapshot_bytes", &PagedKvStats::snapshot_bytes)
        .def_readonly("shared_block_refs", &PagedKvStats::shared_block_refs)
        .def_readonly("prefix_hits", &PagedKvStats::prefix_hits)
        .def_readonly("prefix_misses", &PagedKvStats::prefix_misses)
        .def_readonly("prefix_hit_tokens", &PagedKvStats::prefix_hit_tokens)
        .def_readonly("total_prompt_tokens", &PagedKvStats::total_prompt_tokens)
        .def_readonly("cow_copies", &PagedKvStats::cow_copies)
        .def_readonly("cow_forks", &PagedKvStats::cow_forks)
        .def_readonly("evictions", &PagedKvStats::evictions)
        .def_readonly("evicted_blocks", &PagedKvStats::evicted_blocks)
        .def_readonly("dedup_blocks", &PagedKvStats::dedup_blocks);

    py::class_<PagedKVCacheManager>(m, "PagedKVCacheManager")
        .def(py::init<const PagedKvConfig&>())
        .def("match_prefix", [](PagedKVCacheManager& self, const std::vector<int32_t>& tokens, bool require_snapshot) {
            return self.match_prefix(tokens.data(), static_cast<int64_t>(tokens.size()), require_snapshot);
        }, py::arg("tokens"), py::arg("require_snapshot") = false)
        .def("attach_prefix", [](PagedKVCacheManager& self, int32_t seq_id,
                                 const std::vector<int32_t>& tokens, int64_t prefix_tokens) {
            std::vector<int32_t> bt;
            bool ok = self.attach_prefix(seq_id, tokens.data(), prefix_tokens, bt);
            return py::make_tuple(ok, bt);
        })
        .def("allocate_slots", [](PagedKVCacheManager& self, int32_t seq_id,
                                  int64_t target_positions, int64_t write_from) {
            std::vector<CopyOnWriteOp> cow;
            std::vector<int32_t> bt;
            bool ok = (write_from < 0)
                          ? self.allocate_slots(seq_id, target_positions, cow, bt)
                          : self.allocate_slots(seq_id, target_positions, write_from, cow, bt);
            return py::make_tuple(ok, cow, bt);
        }, py::arg("seq_id"), py::arg("target_positions"), py::arg("write_from") = -1)
        .def("cow_fork_sequence", [](PagedKVCacheManager& self, int32_t src, int32_t dst, int64_t fork_tokens) {
            std::vector<int32_t> bt;
            bool ok = self.cow_fork_sequence(src, dst, fork_tokens, bt);
            return py::make_tuple(ok, bt);
        })
        .def("commit_prefix", [](PagedKVCacheManager& self, int32_t seq_id,
                                 const std::vector<int32_t>& tokens,
                                 py::object snapshot_bytes, int64_t snapshot_pos) {
            if (!snapshot_bytes.is_none() && snapshot_pos > 0) {
                std::string raw = py::cast<std::string>(snapshot_bytes);
                BoundarySnapshot snap;
                snap.pos = snapshot_pos;
                snap.payload = std::make_shared<std::vector<uint8_t>>(raw.begin(), raw.end());
                self.commit_prefix(seq_id, tokens.data(), static_cast<int64_t>(tokens.size()), &snap);
            } else {
                self.commit_prefix(seq_id, tokens.data(), static_cast<int64_t>(tokens.size()), nullptr);
            }
        }, py::arg("seq_id"), py::arg("tokens"), py::arg("snapshot_bytes") = py::none(), py::arg("snapshot_pos") = 0)
        .def("trim_sequence", [](PagedKVCacheManager& self, int32_t seq_id, int64_t keep_positions) {
            std::vector<int32_t> bt;
            self.trim_sequence(seq_id, keep_positions, bt);
            return bt;
        })
        .def("release_sequence", &PagedKVCacheManager::release_sequence)
        .def("block_table", &PagedKVCacheManager::block_table)
        .def("available_blocks", &PagedKVCacheManager::available_blocks)
        .def("evict_to_free", &PagedKVCacheManager::evict_to_free)
        .def("set_eviction_policy", &PagedKVCacheManager::set_eviction_policy)
        .def("stats", &PagedKVCacheManager::stats)
        .def("summary_line", &PagedKVCacheManager::summary_line)
        .def("check_invariants", &PagedKVCacheManager::check_invariants);

    py::class_<CascadePlan>(m, "CascadePlan")
        .def(py::init<>())
        .def_readonly("n_groups", &CascadePlan::n_groups)
        .def_readonly("total_tiles", &CascadePlan::total_tiles)
        .def_readonly("n_independent", &CascadePlan::n_independent)
        .def_readonly("total_seqs", &CascadePlan::total_seqs)
        .def("group_info", [](const CascadePlan& p, int gid) {
            const auto& g = p.groups[gid];
            return py::dict(py::arg("row_start") = g.row_start,
                            py::arg("num_rows") = g.num_rows,
                            py::arg("ref_seq") = g.ref_seq,
                            py::arg("shared_prefix_keys") = g.shared_prefix_keys);
        });

    py::class_<CascadePlanner>(m, "CascadePlanner")
        .def(py::init<int32_t, int32_t>(), py::arg("min_shared_tokens") = 256, py::arg("tile_q") = 32)
        .def("build_plan", [](CascadePlanner& self, const PagedKVCacheManager& mgr,
                              const std::vector<int32_t>& seq_ids,
                              const std::vector<int32_t>& total_keys,
                              uint32_t gqa_ratio) {
            CascadePlan plan;
            std::vector<int32_t> flat_bt;
            uint32_t max_blks = 0;
            int32_t ng = self.build_plan_from_manager(mgr, seq_ids, total_keys, gqa_ratio, plan, flat_bt, max_blks);
            return py::make_tuple(ng, plan, flat_bt, max_blks);
        })
        .def("cluster_cache_hits", &CascadePlanner::cluster_cache_hits)
        .def("cluster_cache_misses", &CascadePlanner::cluster_cache_misses);

    py::class_<MetalDeviceCaps>(m, "MetalDeviceCaps")
        .def_readonly("name", &MetalDeviceCaps::name)
        .def_readonly("architecture", &MetalDeviceCaps::architecture)
        .def_readonly("recommended_working_set_bytes", &MetalDeviceCaps::recommended_working_set_bytes)
        .def_readonly("max_buffer_length", &MetalDeviceCaps::max_buffer_length)
        .def_readonly("max_threads_per_threadgroup", &MetalDeviceCaps::max_threads_per_threadgroup)
        .def_readonly("simd_width", &MetalDeviceCaps::simd_width)
        .def_readonly("has_unified_memory", &MetalDeviceCaps::has_unified_memory)
        .def_readonly("supports_metal4", &MetalDeviceCaps::supports_metal4)
        .def_readonly("supports_mpp_matmul", &MetalDeviceCaps::supports_mpp_matmul)
        .def_readonly("supports_bfloat16", &MetalDeviceCaps::supports_bfloat16);

    py::class_<KernelBenchResult>(m, "KernelBenchResult")
        .def_readonly("gpu_ms", &KernelBenchResult::gpu_ms)
        .def_readonly("wall_ms", &KernelBenchResult::wall_ms)
        .def_readonly("achieved_tflops", &KernelBenchResult::achieved_tflops)
        .def_readonly("achieved_gbps", &KernelBenchResult::achieved_gbps)
        .def_readonly("backend", &KernelBenchResult::backend);

    py::class_<PyUnifiedBuffer, std::shared_ptr<PyUnifiedBuffer>>(m, "UnifiedBuffer")
        .def_property_readonly("bytes", [](const PyUnifiedBuffer& b) { return b.buf.bytes; })
        .def("as_numpy", &PyUnifiedBuffer::as_numpy, py::arg("dtype"), py::arg("shape"))
        .def("copy_from", &PyUnifiedBuffer::copy_from)
        .def("to_bytes", &PyUnifiedBuffer::to_bytes, py::arg("nbytes") = 0);

    py::class_<MetalRuntime, std::shared_ptr<MetalRuntime>>(m, "MetalRuntime")
        .def(py::init<const std::string&, const std::string&>(),
             py::arg("shader_dir"), py::arg("archive_path") = "")
        .def("caps", &MetalRuntime::caps)
        .def("synchronize", &MetalRuntime::synchronize)
        .def("alloc_unified", [](std::shared_ptr<MetalRuntime> self, size_t nbytes) {
            return std::make_shared<PyUnifiedBuffer>(std::move(self), nbytes);
        })
        .def("dispatch_kv_scatter", [](MetalRuntime& self,
                                       const PyUnifiedBuffer& k_in, const PyUnifiedBuffer& v_in,
                                       const PyUnifiedBuffer& slot_map,
                                       const PyUnifiedBuffer& k_pool, const PyUnifiedBuffer& v_pool,
                                       uint32_t n_tokens, uint32_t n_kv_heads, uint32_t head_dim,
                                       KvFormat fmt, uint32_t max_blocks_per_seq, bool wait) {
            KvScatterParams p{};
            p.n_tokens = n_tokens;
            p.n_kv_heads = n_kv_heads;
            p.head_dim = head_dim;
            p.kv_format = static_cast<uint32_t>(fmt);
            p.block_size = kPagedKvBlockSize;
            p.row_bytes = kv_row_bytes(fmt, head_dim);
            p.max_blocks_per_seq = max_blocks_per_seq;
            return self.dispatch_kv_scatter(k_in.buf, v_in.buf, slot_map.buf, k_pool.buf, v_pool.buf, p, wait);
        }, py::arg("k_in"), py::arg("v_in"), py::arg("slot_map"), py::arg("k_pool"), py::arg("v_pool"),
           py::arg("n_tokens"), py::arg("n_kv_heads"), py::arg("head_dim"),
           py::arg("fmt"), py::arg("max_blocks_per_seq") = 0, py::arg("wait") = true)
        .def("dispatch_cow_copy", [](MetalRuntime& self,
                                     const PyUnifiedBuffer& k_pool, const PyUnifiedBuffer& v_pool,
                                     const std::vector<int32_t>& src_blocks,
                                     const std::vector<int32_t>& dst_blocks,
                                     uint32_t n_kv_heads, uint32_t head_dim, KvFormat fmt, bool wait) {
            return self.dispatch_cow_copy(k_pool.buf, v_pool.buf, src_blocks, dst_blocks,
                                          n_kv_heads, kPagedKvBlockSize, kv_row_bytes(fmt, head_dim), wait);
        }, py::arg("k_pool"), py::arg("v_pool"), py::arg("src_blocks"), py::arg("dst_blocks"),
           py::arg("n_kv_heads"), py::arg("head_dim"), py::arg("fmt"), py::arg("wait") = true)
        .def("dispatch_cascade_attention", [](MetalRuntime& self,
                                              const PyUnifiedBuffer& q, const PyUnifiedBuffer& k_pool,
                                              const PyUnifiedBuffer& v_pool, const PyUnifiedBuffer& block_tables,
                                              const CascadePlan& plan, const PyUnifiedBuffer& out,
                                              uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                              KvFormat fmt, uint32_t num_seqs, uint32_t max_blocks_per_seq,
                                              uint32_t n_splits, float scale, float softcap, bool wait) {
            CascadeAttnParams p{};
            p.n_heads = n_heads;
            p.n_kv_heads = n_kv_heads;
            p.head_dim = head_dim;
            p.gqa_ratio = n_heads / n_kv_heads;
            p.kv_format = static_cast<uint32_t>(fmt);
            p.block_size = kPagedKvBlockSize;
            p.row_bytes = kv_row_bytes(fmt, head_dim);
            p.num_seqs = num_seqs;
            p.max_blocks_per_seq = max_blocks_per_seq;
            p.n_splits = n_splits;
            p.scale = scale;
            p.logit_softcap = softcap;
            return self.dispatch_cascade_attention(q.buf, k_pool.buf, v_pool.buf, block_tables.buf, plan, p, out.buf, wait);
        }, py::arg("q"), py::arg("k_pool"), py::arg("v_pool"), py::arg("block_tables"),
           py::arg("plan"), py::arg("out"), py::arg("n_heads"), py::arg("n_kv_heads"), py::arg("head_dim"),
           py::arg("fmt"), py::arg("num_seqs"), py::arg("max_blocks_per_seq"),
           py::arg("n_splits") = 4, py::arg("scale") = 0.0883883476f, py::arg("softcap") = 0.0f, py::arg("wait") = true)
        .def("dispatch_baseline_paged_attention", [](MetalRuntime& self,
                                                     const PyUnifiedBuffer& q, const PyUnifiedBuffer& k_pool,
                                                     const PyUnifiedBuffer& v_pool, const PyUnifiedBuffer& block_tables,
                                                     const CascadePlan& plan, const PyUnifiedBuffer& out,
                                                     uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                                     KvFormat fmt, uint32_t num_seqs, uint32_t max_blocks_per_seq,
                                                     uint32_t n_splits, float scale, float softcap, bool wait) {
            CascadeAttnParams p{};
            p.n_heads = n_heads;
            p.n_kv_heads = n_kv_heads;
            p.head_dim = head_dim;
            p.gqa_ratio = n_heads / n_kv_heads;
            p.kv_format = static_cast<uint32_t>(fmt);
            p.block_size = kPagedKvBlockSize;
            p.row_bytes = kv_row_bytes(fmt, head_dim);
            p.num_seqs = num_seqs;
            p.max_blocks_per_seq = max_blocks_per_seq;
            p.n_splits = n_splits;
            p.scale = scale;
            p.logit_softcap = softcap;
            return self.dispatch_baseline_paged_attention(q.buf, k_pool.buf, v_pool.buf, block_tables.buf, plan, p, out.buf, wait);
        }, py::arg("q"), py::arg("k_pool"), py::arg("v_pool"), py::arg("block_tables"),
           py::arg("plan"), py::arg("out"), py::arg("n_heads"), py::arg("n_kv_heads"), py::arg("head_dim"),
           py::arg("fmt"), py::arg("num_seqs"), py::arg("max_blocks_per_seq"),
           py::arg("n_splits") = 4, py::arg("scale") = 0.0883883476f, py::arg("softcap") = 0.0f, py::arg("wait") = true)
        .def("dispatch_build_expert_tiles", [](MetalRuntime& self,
                                               const PyUnifiedBuffer& counts, const PyUnifiedBuffer& offsets,
                                               const PyUnifiedBuffer& descs, const PyUnifiedBuffer& total_out,
                                               uint32_t n_experts, uint32_t tile_tokens, bool wait) {
            return self.dispatch_build_expert_tiles(counts.buf, offsets.buf, descs.buf, total_out.buf,
                                                    n_experts, tile_tokens, wait);
        }, py::arg("counts"), py::arg("offsets"), py::arg("descs"), py::arg("total_out"),
           py::arg("n_experts"), py::arg("tile_tokens") = 16, py::arg("wait") = true)
        .def("dispatch_moe_conv_finish", [](MetalRuntime& self,
                                            const PyUnifiedBuffer& expert_rows, const PyUnifiedBuffer& weights,
                                            const PyUnifiedBuffer& taps, const PyUnifiedBuffer& ring,
                                            const PyUnifiedBuffer& resid, const PyUnifiedBuffer& positions,
                                            const PyUnifiedBuffer& out,
                                            uint32_t n_rows, uint32_t width, uint32_t top_k,
                                            uint32_t conv_len, uint32_t conv_ring, bool wait) {
            MoeConvFinishParams p{};
            p.n_rows = n_rows;
            p.width = width;
            p.top_k = top_k;
            p.conv_len = conv_len;
            p.conv_ring = conv_ring;
            p.inv_sqrt_conv_p1 = 1.0f / std::sqrt(static_cast<float>(conv_len) + 1.0f);
            return self.dispatch_moe_conv_finish(expert_rows.buf, weights.buf, taps.buf, ring.buf,
                                                 resid.buf, positions.buf, out.buf, p, wait);
        }, py::arg("expert_rows"), py::arg("weights"), py::arg("taps"), py::arg("ring"),
           py::arg("resid"), py::arg("positions"), py::arg("out"),
           py::arg("n_rows"), py::arg("width"), py::arg("top_k"),
           py::arg("conv_len") = 4, py::arg("conv_ring") = 8, py::arg("wait") = true)
        .def("dispatch_m5_gemm", [](MetalRuntime& self,
                                    const PyUnifiedBuffer& A, const PyUnifiedBuffer& B,
                                    const PyUnifiedBuffer& scales_B, const PyUnifiedBuffer& C,
                                    uint32_t M, uint32_t N, uint32_t K,
                                    uint32_t quant_bits, uint32_t group_size,
                                    int warmup, int iters) {
            MppGemmParams p{};
            p.M = M;
            p.N = N;
            p.K = K;
            p.group_size = group_size;
            p.quant_bits = quant_bits;
            return self.dispatch_m5_gemm(A.buf, B.buf, scales_B.buf, C.buf, p, warmup, iters);
        }, py::arg("A"), py::arg("B"), py::arg("scales_B"), py::arg("C"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("quant_bits") = 16, py::arg("group_size") = 32,
           py::arg("warmup") = 3, py::arg("iters") = 20);

    py::class_<NativeStepStats>(m, "NativeStepStats")
        .def_readonly("wall_ms", &NativeStepStats::wall_ms)
        .def_readonly("gpu_ms", &NativeStepStats::gpu_ms)
        .def_readonly("next_token", &NativeStepStats::next_token);

    py::class_<NativeBenchStats>(m, "NativeBenchStats")
        .def_readonly("prompt_tokens", &NativeBenchStats::prompt_tokens)
        .def_readonly("cached_prompt_tokens", &NativeBenchStats::cached_prompt_tokens)
        .def_readonly("generated_tokens", &NativeBenchStats::generated_tokens)
        .def_readonly("prefill_ms", &NativeBenchStats::prefill_ms)
        .def_readonly("decode_ms", &NativeBenchStats::decode_ms)
        .def_readonly("prefill_tps", &NativeBenchStats::prefill_tps)
        .def_readonly("decode_tps", &NativeBenchStats::decode_tps)
        .def_readonly("avg_gpu_ms", &NativeBenchStats::avg_gpu_ms)
        .def_readonly("verify_steps", &NativeBenchStats::verify_steps)
        .def_readonly("total_drafted", &NativeBenchStats::total_drafted)
        .def_readonly("total_accepted", &NativeBenchStats::total_accepted)
        .def_readonly("ngram_hits", &NativeBenchStats::ngram_hits)
        .def_readonly("mean_tokens_per_step", &NativeBenchStats::mean_tokens_per_step)
        .def_readonly("acceptance_rate", &NativeBenchStats::acceptance_rate)
        .def_readonly("draft_ms_total", &NativeBenchStats::draft_ms_total)
        .def_readonly("verify_ms_total", &NativeBenchStats::verify_ms_total)
        .def_readonly("output_tokens", &NativeBenchStats::output_tokens);

    py::class_<GenerateOptions>(m, "GenerateOptions")
        .def(py::init<>())
        .def_readwrite("max_new_tokens", &GenerateOptions::max_new_tokens)
        .def_readwrite("temperature", &GenerateOptions::temperature)
        .def_readwrite("top_p", &GenerateOptions::top_p)
        .def_readwrite("top_k", &GenerateOptions::top_k)
        .def_readwrite("min_p", &GenerateOptions::min_p)
        .def_readwrite("seed", &GenerateOptions::seed)
        .def_readwrite("stop_on_eos", &GenerateOptions::stop_on_eos)
        .def_readwrite("stop_tokens", &GenerateOptions::stop_tokens)
        .def_readwrite("use_dflash2", &GenerateOptions::use_dflash2)
        .def_readwrite("use_ngram", &GenerateOptions::use_ngram)
        .def_readwrite("verify_k", &GenerateOptions::verify_k)
        .def_readwrite("draft_block", &GenerateOptions::draft_block)
        .def_readwrite("multistep_k", &GenerateOptions::multistep_k)
        .def_readwrite("reuse_prefix_cache", &GenerateOptions::reuse_prefix_cache);

    py::class_<BatchBenchStats>(m, "BatchBenchStats")
        .def_readonly("num_seqs", &BatchBenchStats::num_seqs)
        .def_readonly("total_prompt_tokens", &BatchBenchStats::total_prompt_tokens)
        .def_readonly("total_cached_prefix_tokens", &BatchBenchStats::total_cached_prefix_tokens)
        .def_readonly("total_generated_tokens", &BatchBenchStats::total_generated_tokens)
        .def_readonly("radix_prefix_hits", &BatchBenchStats::radix_prefix_hits)
        .def_readonly("cascade_families", &BatchBenchStats::cascade_families)
        .def_readonly("decode_steps", &BatchBenchStats::decode_steps)
        .def_readonly("prefill_ms", &BatchBenchStats::prefill_ms)
        .def_readonly("decode_ms", &BatchBenchStats::decode_ms)
        .def_readonly("agg_decode_tps", &BatchBenchStats::agg_decode_tps)
        .def_readonly("per_user_decode_tps", &BatchBenchStats::per_user_decode_tps)
        .def_readonly("outputs", &BatchBenchStats::outputs);

    py::class_<Inkling2NativeEngine>(m, "Inkling2NativeEngine")
        .def(py::init<const std::string&, const std::string&, uint32_t, uint32_t, uint32_t>(),
             py::arg("pack_path"), py::arg("shader_path"),
             py::arg("max_seq_len") = 4096, py::arg("max_batch_tokens") = 64,
             py::arg("full_kv_format") = 0)
        .def("reset", &Inkling2NativeEngine::reset)
        .def("forward", &Inkling2NativeEngine::forward,
             py::arg("token_ids"),
             py::arg("compute_all_logits") = false,
             py::arg("capture_dflash_features") = false)
        .def("decode_one", &Inkling2NativeEngine::decode_one,
             py::arg("token_id"),
             py::arg("capture_dflash_features") = false)
        .def("save_conv_snapshot", &Inkling2NativeEngine::save_conv_snapshot)
        .def("rollback_to", &Inkling2NativeEngine::rollback_to, py::arg("new_pos"))
        .def("get_logits", [](const Inkling2NativeEngine& self, uint32_t t_idx) {
            auto v = self.get_logits(t_idx);
            py::array_t<float> arr(v.size());
            std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(float));
            return arr;
        }, py::arg("t_idx") = 0)
        .def("get_captured_features", [](const Inkling2NativeEngine& self, uint32_t T) {
            auto v = self.get_captured_features(T);
            py::array_t<float> arr({py::ssize_t(4), py::ssize_t(T), py::ssize_t(self.config().hidden_size)});
            std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(float));
            return arr;
        }, py::arg("T"))
        .def("get_last_hidden", [](const Inkling2NativeEngine& self, uint32_t T) {
            auto v = self.get_last_hidden(T);
            py::array_t<float> arr({py::ssize_t(T), py::ssize_t(self.config().hidden_size)});
            std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(float));
            return arr;
        }, py::arg("T") = 1)
        .def("generate_greedy", &Inkling2NativeEngine::generate_greedy,
             py::arg("prompt_tokens"), py::arg("max_new_tokens"), py::arg("stop_on_eos") = true)
        .def("generate_multistep_greedy", &Inkling2NativeEngine::generate_multistep_greedy,
             py::arg("prompt_tokens"), py::arg("max_new_tokens"),
             py::arg("steps_per_cb") = 8, py::arg("stop_on_eos") = true)
        .def("load_dflash2", &Inkling2NativeEngine::load_dflash2, py::arg("dflash_pack_path"))
        .def("has_dflash2", &Inkling2NativeEngine::has_dflash2)
        .def("generate_speculative_greedy", &Inkling2NativeEngine::generate_speculative_greedy,
             py::arg("prompt_tokens"), py::arg("max_new_tokens"),
             py::arg("verify_k") = 4, py::arg("draft_block") = 8, py::arg("stop_on_eos") = true)
        .def("generate_stream", [](Inkling2NativeEngine& self,
                                   const std::vector<int32_t>& prompt_tokens,
                                   const GenerateOptions& opts,
                                   py::object callback) {
            std::function<bool(int32_t)> cb;
            if (!callback.is_none()) {
                cb = [&callback](int32_t tok) -> bool {
                    py::gil_scoped_acquire gil;
                    py::object r = callback(tok);
                    return r.is_none() ? true : py::cast<bool>(r);
                };
            }
            py::gil_scoped_release release;
            return self.generate_stream(prompt_tokens, opts, std::move(cb));
        }, py::arg("prompt_tokens"), py::arg("opts") = GenerateOptions(), py::arg("callback") = py::none())
        .def("generate_batch", [](Inkling2NativeEngine& self,
                                  const std::vector<std::vector<int32_t>>& prompts,
                                  uint32_t max_new_tokens,
                                  bool stop_on_eos) {
            py::gil_scoped_release release;
            return self.generate_batch(prompts, max_new_tokens, stop_on_eos);
        }, py::arg("prompts"), py::arg("max_new_tokens") = 128, py::arg("stop_on_eos") = true)
        .def("profile_decode_step", &Inkling2NativeEngine::profile_decode_step, py::arg("token_id"))
        .def("current_pos", &Inkling2NativeEngine::current_pos)
        .def("max_seq_len", &Inkling2NativeEngine::max_seq_len)
        .def("full_kv_format", &Inkling2NativeEngine::full_kv_format)
        .def("kv_cache_bytes", &Inkling2NativeEngine::kv_cache_bytes)
        .def("device_info", &Inkling2NativeEngine::device_info);
}
