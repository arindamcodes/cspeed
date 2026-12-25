// include/basalt/core/paged_kv_manager.hpp - Modular MAX-style PagedKVCacheManager:
// block-table paged KV allocator, compact Radix Trie prefix cache, pluggable LRU/LFU
// leaf-first cascading eviction, Copy-on-Write (CoW) sequence forking, and hybrid
// boundary state snapshots (for sliding-window / short-convolution hybrid models).
#pragma once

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

namespace basalt::core {

constexpr int kPagedKvBlockSize = 32;
constexpr int kPagedKvBlockShift = 5;
constexpr int kPagedKvBlockMask = kPagedKvBlockSize - 1;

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
    size_t max_snapshot_bytes = 8192ull << 20;  ///< host RAM cap for hybrid boundary snapshots (8 GiB default)
};

struct CopyOnWriteOp {
    int32_t src_block = -1;
    int32_t dst_block = -1;
};

/// Opaque hybrid recurrent/sliding-window state snapshot attached to a prefix position
/// (for Inkling-2: the 40 sliding-window rings + short-conv rings + DSpark drafter state).
struct BoundarySnapshot {
    int64_t pos = 0;                               ///< exact token position this snapshot represents
    std::shared_ptr<std::vector<uint8_t>> payload; ///< serialized running state + optional drafter cells
    uint64_t bytes() const { return payload ? (uint64_t) payload->size() : 0; }
};

struct PrefixMatch {
    int64_t matched_tokens = 0;          ///< longest block-aligned token prefix found in the Radix Trie
    int64_t resumable_tokens = 0;        ///< deepest prefix position with a valid BoundarySnapshot (or matched_tokens if !require_snapshot)
    int32_t matched_node_id = 0;         ///< deepest matched RadixNode id (0 = root / miss)
    int32_t resumable_node_id = 0;       ///< RadixNode id holding the resumable BoundarySnapshot
    std::vector<int32_t> block_ids;      ///< physical block IDs covering [0 .. matched_tokens)
    BoundarySnapshot snapshot;           ///< boundary snapshot at resumable_tokens (if any)
};

struct PagedKvStats {
    int32_t total_blocks = 0;
    int32_t free_blocks = 0;
    int32_t active_blocks = 0;           ///< physical blocks with active_refs > 0
    int32_t cached_blocks = 0;           ///< physical blocks with active_refs == 0 && in_radix
    int32_t radix_nodes = 0;
    int32_t evictable_leaves = 0;
    int32_t active_sequences = 0;
    int32_t boundary_snapshots = 0;
    uint64_t snapshot_bytes = 0;
    uint64_t shared_block_refs = 0;      ///< sum of (active_refs - 1) over all shared active blocks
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

/// Modular MAX-style PagedKVCacheManager.
/// Thread-safe: all public methods lock `mu_`.
class PagedKVCacheManager {
public:
    explicit PagedKVCacheManager(const PagedKvConfig& cfg);
    ~PagedKVCacheManager() = default;

    PagedKVCacheManager(const PagedKVCacheManager&) = delete;
    PagedKVCacheManager& operator=(const PagedKVCacheManager&) = delete;

    const PagedKvConfig& config() const { return cfg_; }
    int block_size() const { return cfg_.block_size; }
    int32_t num_blocks() const { return cfg_.num_blocks; }

    /// Look up the longest cached prefix for `tokens[0..n_tokens)`.
    /// When `require_snapshot` is true, `resumable_tokens` is capped at the deepest
    /// matched position that also has an attached BoundarySnapshot (needed for hybrid SWA/conv models).
    PrefixMatch match_prefix(const int32_t* tokens, int64_t n_tokens, bool require_snapshot = false);

    /// Check whether an exact committed prefix `[0 .. pos)` already has a BoundarySnapshot attached.
    /// Does not mutate LRU/LFU stats or hit counters; used to skip redundant GPU->Host snapshot copies.
    bool has_snapshot(const int32_t* tokens, int64_t pos) const;

    /// Attach sequence `seq_id` to a matched prefix of length `prefix_tokens` (must be a multiple of block_size
    /// when attaching purely from the Radix Trie, or <= matched_tokens). Zero-copy: increments refcounts
    /// and pins the Radix Trie path so ancestor blocks cannot be evicted while `seq_id` is live.
    /// Any previously held blocks of `seq_id` are released first.
    bool attach_prefix(int32_t seq_id, const int32_t* tokens, int64_t prefix_tokens,
                       std::vector<int32_t>& out_block_table);

    /// Ensure `seq_id` has writable physical blocks covering `[write_from .. target_positions)`.
    /// - Blocks `< write_from / block_size` stay untouched (and remain zero-copy shared if read-only).
    /// - Any existing block in `[write_from / block_size .. ceil(target_positions / block_size))` that is
    ///   shared (`active_refs > 1`) or committed in the Radix Trie triggers Copy-on-Write (`out_cow_ops`).
    /// - Missing blocks are allocated from the free queue, triggering cascading leaf-first LRU/LFU eviction
    ///   from the Radix Trie if needed.
    /// Returns false (with zero side-effects to `seq_id`) if not enough physical blocks can be freed.
    bool allocate_slots(int32_t seq_id, int64_t target_positions, int64_t write_from,
                        std::vector<CopyOnWriteOp>& out_cow_ops, std::vector<int32_t>& out_block_table);

    /// Convenience overload: allocate assuming writes begin at `write_from = seq.known_tokens` (append).
    bool allocate_slots(int32_t seq_id, int64_t target_positions,
                        std::vector<CopyOnWriteOp>& out_cow_ops, std::vector<int32_t>& out_block_table);

    /// Copy-on-Write fork: `dst_seq_id` inherits `src_seq_id`'s physical block table for `[0 .. fork_tokens)`
    /// zero-copy (incrementing active_refs). Subsequent writes by either sequence trigger CoW lazily.
    bool cow_fork_sequence(int32_t src_seq_id, int32_t dst_seq_id, int64_t fork_tokens,
                           std::vector<int32_t>& out_dst_block_table);

    /// Commit all complete `block_size`-aligned blocks of `seq_id` up to `n_tokens` into the Radix Trie.
    /// If identical prefix blocks already exist in the trie, deduplicates `seq_id`'s block table to the
    /// canonical physical blocks and immediately frees the duplicate physical blocks.
    /// Optionally attaches `snapshot` (hybrid SWA/conv state) at position `snapshot->pos` (must be <= n_tokens
    /// and aligned to a committed prefix length).
    void commit_prefix(int32_t seq_id, const int32_t* tokens, int64_t n_tokens,
                       const BoundarySnapshot* snapshot = nullptr);

    /// Trim `seq_id` down to `keep_positions` tokens, releasing tail blocks past `ceil(keep_positions / block_size)`.
    void trim_sequence(int32_t seq_id, int64_t keep_positions, std::vector<int32_t>& out_block_table);

    /// Release all active references held by `seq_id`. Committed blocks stay cached in the Radix Trie
    /// (becoming evictable once their node's lock_count reaches 0 and it is a leaf); uncommitted blocks
    /// immediately return to the free queue.
    void release_sequence(int32_t seq_id);

    /// Copy the current block table of `seq_id`.
    std::vector<int32_t> block_table(int32_t seq_id) const;

    /// Check how many blocks are currently free or evictable (available for new allocations).
    int32_t available_blocks() const;

    /// Explicitly evict up to `target_free_blocks` from unreferenced Radix Trie leaves.
    int32_t evict_to_free(int32_t target_free_blocks);

    /// Switch eviction policy at runtime (re-indexes evictable leaves).
    void set_eviction_policy(PagedEvictionPolicy policy);

    /// Snapshot current telemetry counters.
    PagedKvStats stats() const;

    /// Format a single-line human-readable telemetry summary.
    std::string summary_line() const;

    /// Verify all internal invariants (for unit tests / debug checks). Returns empty string on OK.
    std::string check_invariants() const;

private:
    struct BlockMeta {
        int32_t id = -1;
        int32_t active_refs = 0;   ///< number of live sequences referencing this physical block
        bool in_radix = false;     ///< owned/indexed by a RadixNode
        int32_t radix_node_id = -1;
        uint64_t block_hash = 0;
    };

    struct RadixNode {
        int32_t id = 0;
        int32_t parent_id = -1;
        bool alive = false;
        uint64_t first_block_hash = 0;
        uint64_t end_hash = 0;
        std::vector<int32_t> tokens;         ///< length == blocks.size() * block_size
        std::vector<int32_t> blocks;         ///< physical block IDs
        std::unordered_map<uint64_t, std::vector<int32_t>> children;
        int32_t busy_blocks = 0;             ///< count of blocks in `blocks` with active_refs > 0
        uint64_t last_access_ts = 0;
        uint64_t access_freq = 0;
        std::map<int64_t, BoundarySnapshot> snapshots; ///< offset (1..tokens.size()) -> snapshot
    };

    struct SequenceEntry {
        std::vector<int32_t> block_table;
        int64_t logical_tokens = 0;          ///< tracked logical token length
    };

    struct EvictKey {
        uint64_t primary = 0;    ///< Lru: last_access_ts; Lfu: access_freq
        uint64_t secondary = 0;  ///< Lru: 0;              Lfu: last_access_ts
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
    int64_t node_depth_tokens(int32_t node_id) const;

    PagedKvConfig cfg_;
    mutable std::mutex mu_;
    uint64_t clock_ = 0;

    std::vector<BlockMeta> blocks_;
    std::deque<int32_t> free_blocks_;
    std::vector<RadixNode> nodes_;
    std::vector<int32_t> free_node_ids_;
    std::set<EvictKey> evictable_leaves_;
    std::unordered_map<int32_t, SequenceEntry> seqs_;

    // Snapshot LRU tracking across nodes: (ts, node_id, offset)
    struct SnapOrderKey {
        uint64_t ts = 0;
        int32_t node_id = 0;
        int64_t offset = 0;
        bool operator<(const SnapOrderKey& o) const {
            if (ts != o.ts) return ts < o.ts;
            if (node_id != o.node_id) return node_id < o.node_id;
            return offset < o.offset;
        }
    };
    uint64_t snapshot_bytes_ = 0;
    int32_t snapshot_count_ = 0;
    int32_t cached_block_count_ = 0;
    int32_t active_block_count_ = 0;
    int32_t live_radix_nodes_ = 0;

    // Counters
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

}  // namespace basalt::core
