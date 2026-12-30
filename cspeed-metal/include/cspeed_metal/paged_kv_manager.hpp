// include/cspeed_metal/paged_kv_manager.hpp
// Modular MAX-style PagedKVCacheManager ported from Arindam's cspeed engine and extended
// for Apple Silicon Unified Memory (zero-copy block tables, Radix Trie prefix cache with
// mid-edge splitting, CoW block forking, pluggable LRU/LFU leaf-first eviction, and
// hybrid sliding-window / short-conv / DFlash2 BoundarySnapshot with linear-branch pruning).
#pragma once

#include "cspeed_metal/kernels_abi.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace cspeed_metal {

enum class PagedEvictionPolicy : uint8_t {
    Lru = 0,
    Lfu = 1,
};

inline const char* paged_eviction_name(PagedEvictionPolicy p) {
    return p == PagedEvictionPolicy::Lfu ? "lfu" : "lru";
}

struct PagedKvConfig {
    int block_size = kPagedKvBlockSize;
    int32_t num_blocks = 0;
    PagedEvictionPolicy eviction = PagedEvictionPolicy::Lru;
    bool enable_prefix_cache = true;
    bool enable_cow = true;
    /// Unified-memory RAM cap for hybrid boundary snapshots (2 GiB default on 24 GB M5).
    size_t max_snapshot_bytes = 2048ull << 20;
};

struct CopyOnWriteOp {
    int32_t src_block = -1;
    int32_t dst_block = -1;
};

/// Hybrid recurrent / sliding-window / short-conv / DFlash2 boundary state snapshot
/// attached to a Radix Trie prefix position.
struct BoundarySnapshot {
    int64_t pos = 0;
    std::shared_ptr<std::vector<uint8_t>> payload;
    uint64_t bytes() const { return payload ? static_cast<uint64_t>(payload->size()) : 0; }
};

struct PrefixMatch {
    int64_t matched_tokens = 0;
    int64_t resumable_tokens = 0;
    int32_t matched_node_id = 0;
    int32_t resumable_node_id = 0;
    std::vector<int32_t> block_ids;
    BoundarySnapshot snapshot;
};

struct PagedKvStats {
    int32_t total_blocks = 0;
    int32_t free_blocks = 0;
    int32_t active_blocks = 0;
    int32_t cached_blocks = 0;
    int32_t radix_nodes = 0;
    int32_t evictable_leaves = 0;
    int32_t active_sequences = 0;
    int32_t boundary_snapshots = 0;
    uint64_t snapshot_bytes = 0;
    uint64_t shared_block_refs = 0;
    uint64_t prefix_hits = 0;
    uint64_t prefix_misses = 0;
    uint64_t prefix_hit_tokens = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t cow_copies = 0;
    uint64_t cow_forks = 0;
    uint64_t evictions = 0;
    uint64_t evicted_blocks = 0;
    uint64_t dedup_blocks = 0;
};

class PagedKVCacheManager {
public:
    explicit PagedKVCacheManager(const PagedKvConfig& cfg);
    ~PagedKVCacheManager() = default;

    PagedKVCacheManager(const PagedKVCacheManager&) = delete;
    PagedKVCacheManager& operator=(const PagedKVCacheManager&) = delete;

    const PagedKvConfig& config() const { return cfg_; }
    int block_size() const { return cfg_.block_size; }
    int32_t num_blocks() const { return cfg_.num_blocks; }

    PrefixMatch match_prefix(const int32_t* tokens, int64_t n_tokens, bool require_snapshot = false);
    bool has_snapshot(const int32_t* tokens, int64_t pos) const;

    bool attach_prefix(int32_t seq_id, const int32_t* tokens, int64_t prefix_tokens,
                       std::vector<int32_t>& out_block_table);

    bool allocate_slots(int32_t seq_id, int64_t target_positions, int64_t write_from,
                        std::vector<CopyOnWriteOp>& out_cow_ops, std::vector<int32_t>& out_block_table);

    bool allocate_slots(int32_t seq_id, int64_t target_positions,
                        std::vector<CopyOnWriteOp>& out_cow_ops, std::vector<int32_t>& out_block_table);

    bool cow_fork_sequence(int32_t src_seq_id, int32_t dst_seq_id, int64_t fork_tokens,
                           std::vector<int32_t>& out_dst_block_table);

    void commit_prefix(int32_t seq_id, const int32_t* tokens, int64_t n_tokens,
                       const BoundarySnapshot* snapshot = nullptr);

    void trim_sequence(int32_t seq_id, int64_t keep_positions, std::vector<int32_t>& out_block_table);
    void release_sequence(int32_t seq_id);

    std::vector<int32_t> block_table(int32_t seq_id) const;
    int64_t sequence_tokens(int32_t seq_id) const;
    uint64_t sequence_prefix_gen(int32_t seq_id) const;

    int32_t available_blocks() const;
    int32_t evict_to_free(int32_t target_free_blocks);
    void set_eviction_policy(PagedEvictionPolicy policy);

    PagedKvStats stats() const;
    std::string summary_line() const;
    std::string check_invariants() const;

private:
    struct BlockMeta {
        int32_t id = -1;
        int32_t active_refs = 0;
        bool in_radix = false;
        int32_t radix_node_id = -1;
        uint64_t block_hash = 0;
    };

    struct RadixNode {
        int32_t id = 0;
        int32_t parent_id = -1;
        bool alive = false;
        uint64_t first_block_hash = 0;
        uint64_t end_hash = 0;
        std::vector<int32_t> tokens;
        std::vector<int32_t> blocks;
        std::unordered_map<uint64_t, std::vector<int32_t>> children;
        int32_t busy_blocks = 0;
        uint64_t last_access_ts = 0;
        uint64_t access_freq = 0;
        std::map<int64_t, BoundarySnapshot> snapshots;
    };

    struct SequenceEntry {
        std::vector<int32_t> block_table;
        int64_t logical_tokens = 0;
        uint64_t prefix_gen = 0;  ///< Bumped whenever prefix blocks change (for O(1) CascadePlan caching)
    };

    struct EvictKey {
        uint64_t primary = 0;
        uint64_t secondary = 0;
        int32_t node_id = 0;
        bool operator<(const EvictKey& o) const {
            if (primary != o.primary) return primary < o.primary;
            if (secondary != o.secondary) return secondary < o.secondary;
            return node_id < o.node_id;
        }
    };

    static uint64_t hash_block(uint64_t parent_hash, const int32_t* tokens, int block_size);
    int32_t blocks_for(int64_t positions) const;
    EvictKey evict_key_of(const RadixNode& n) const;
    bool is_evictable_leaf(const RadixNode& n) const;
    void sync_evictable(int32_t node_id, bool was_evictable, EvictKey old_key);
    void touch_node_path(int32_t leaf_node_id);
    void inc_block_ref_locked(int32_t blk);
    void dec_block_ref_locked(int32_t blk);
    int32_t find_child(const RadixNode& parent, uint64_t blk_hash, const int32_t* first_blk_tokens) const;
    int32_t split_node_above(int32_t node_id, int32_t split_blocks);
    int32_t alloc_node_id();
    int32_t pop_free_block_locked();
    bool evict_one_leaf_locked();
    void enforce_snapshot_budget_locked();
    void release_sequence_locked(int32_t seq_id);

    PagedKvConfig cfg_;
    mutable std::mutex mu_;
    uint64_t clock_ = 0;

    std::vector<BlockMeta> blocks_;
    std::deque<int32_t> free_blocks_;
    std::vector<RadixNode> nodes_;
    std::vector<int32_t> free_node_ids_;
    std::set<EvictKey> evictable_leaves_;
    std::unordered_map<int32_t, SequenceEntry> seqs_;

    int32_t active_block_count_ = 0;
    int32_t cached_block_count_ = 0;
    int32_t live_radix_nodes_ = 0;
    int32_t snapshot_count_ = 0;
    uint64_t snapshot_bytes_ = 0;

    uint64_t prefix_hits_ = 0;
    uint64_t prefix_misses_ = 0;
    uint64_t prefix_hit_tokens_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t cow_copies_ = 0;
    uint64_t cow_forks_ = 0;
    uint64_t evictions_ = 0;
    uint64_t evicted_blocks_ = 0;
    uint64_t dedup_blocks_ = 0;
};

}  // namespace cspeed_metal
