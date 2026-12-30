// include/cspeed_metal/cascade_planner.hpp
// Multi-Family Shared-Prefix CascadePlan builder (ported from cspeed session_decode.cpp).
// Groups concurrent sequences sharing physical KV prefix blocks into up to 8 families
// (plus independent users in the same batch), with prefix-generation caching so steady-state
// decode steps perform O(C) integer checks instead of O(C^2 * blocks) comparisons.
#pragma once

#include "cspeed_metal/kernels_abi.hpp"
#include "cspeed_metal/paged_kv_manager.hpp"

#include <cstdint>
#include <vector>

namespace cspeed_metal {

struct BatchSeqView {
    int32_t seq_id = -1;
    int32_t total_keys = 0;
    uint64_t prefix_gen = 0;
    std::vector<int32_t> block_table;
};

class CascadePlanner {
public:
    explicit CascadePlanner(int32_t min_shared_tokens = 256, int32_t tile_q = 16);

    /// Build a device-ready CascadePlan from active sequences in a decode batch.
    /// Returns the number of shared-prefix families discovered (0..kMaxCascadeGroups).
    int32_t build_plan(const std::vector<BatchSeqView>& seqs,
                       uint32_t gqa_ratio,
                       CascadePlan& out_plan,
                       std::vector<int32_t>& out_flat_block_tables,
                       uint32_t& out_max_blocks_per_seq);

    /// Convenience overload reading directly from a PagedKVCacheManager.
    int32_t build_plan_from_manager(const PagedKVCacheManager& mgr,
                                    const std::vector<int32_t>& seq_ids,
                                    const std::vector<int32_t>& total_keys,
                                    uint32_t gqa_ratio,
                                    CascadePlan& out_plan,
                                    std::vector<int32_t>& out_flat_block_tables,
                                    uint32_t& out_max_blocks_per_seq);

    uint64_t cluster_cache_hits() const { return cache_hits_; }
    uint64_t cluster_cache_misses() const { return cache_misses_; }
    void invalidate_cache() { clusters_valid_ = false; }

private:
    struct CachedCluster {
        int32_t ref_seg = 0;
        int32_t common_blks = 0;
        std::vector<int32_t> segs;
    };

    int32_t min_shared_blks_;
    int32_t tile_q_;
    bool clusters_valid_ = false;
    std::vector<int32_t> last_seq_ids_;
    std::vector<uint64_t> last_prefix_gens_;
    std::vector<CachedCluster> cached_clusters_;
    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;
};

}  // namespace cspeed_metal
