// src/paged_kv_manager.cpp - Modular MAX-style PagedKVCacheManager for Apple Silicon Unified Memory.
#include "cspeed_metal/paged_kv_manager.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>

namespace cspeed_metal {

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

}  // namespace

uint64_t PagedKVCacheManager::hash_block(uint64_t parent_hash, const int32_t* tokens, int block_size) {
    uint64_t h = splitmix64(parent_hash ^ 0x517cc1b727220a95ull);
    for (int i = 0; i < block_size; ++i) {
        h ^= splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) +
                        static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull);
        h = (h << 13) | (h >> 51);
        h = h * 5 + 0xe6546b64ull;
    }
    return splitmix64(h);
}

PagedKVCacheManager::PagedKVCacheManager(const PagedKvConfig& cfg) : cfg_(cfg) {
    if (cfg_.block_size <= 0) cfg_.block_size = kPagedKvBlockSize;
    if (cfg_.num_blocks < 0) cfg_.num_blocks = 0;
    blocks_.resize(static_cast<size_t>(cfg_.num_blocks));
    for (int32_t i = 0; i < cfg_.num_blocks; ++i) {
        blocks_[static_cast<size_t>(i)].id = i;
        free_blocks_.push_back(i);
    }
    RadixNode root;
    root.id = 0;
    root.parent_id = -1;
    root.alive = true;
    root.end_hash = 0xcbf29ce484222325ull;
    nodes_.push_back(std::move(root));
}

int32_t PagedKVCacheManager::blocks_for(int64_t positions) const {
    if (positions <= 0) return 0;
    return static_cast<int32_t>((positions + cfg_.block_size - 1) / cfg_.block_size);
}

PagedKVCacheManager::EvictKey PagedKVCacheManager::evict_key_of(const RadixNode& n) const {
    if (cfg_.eviction == PagedEvictionPolicy::Lfu) return {n.access_freq, n.last_access_ts, n.id};
    return {n.last_access_ts, 0, n.id};
}

bool PagedKVCacheManager::is_evictable_leaf(const RadixNode& n) const {
    return n.alive && n.id != 0 && n.busy_blocks == 0 && n.children.empty();
}

void PagedKVCacheManager::sync_evictable(int32_t node_id, bool was_evictable, EvictKey old_key) {
    if (node_id <= 0 || node_id >= static_cast<int32_t>(nodes_.size())) return;
    const RadixNode& n = nodes_[static_cast<size_t>(node_id)];
    const bool now_evictable = is_evictable_leaf(n);
    if (was_evictable) evictable_leaves_.erase(old_key);
    if (now_evictable) evictable_leaves_.insert(evict_key_of(n));
}

void PagedKVCacheManager::touch_node_path(int32_t leaf_node_id) {
    const uint64_t ts = ++clock_;
    int32_t cur = leaf_node_id;
    while (cur > 0) {
        RadixNode& n = nodes_[static_cast<size_t>(cur)];
        const bool was_ev = is_evictable_leaf(n);
        const EvictKey old_key = evict_key_of(n);
        n.last_access_ts = ts;
        n.access_freq += 1;
        sync_evictable(cur, was_ev, old_key);
        cur = n.parent_id;
    }
}

void PagedKVCacheManager::inc_block_ref_locked(int32_t blk) {
    BlockMeta& m = blocks_[static_cast<size_t>(blk)];
    if (m.active_refs == 0) {
        ++active_block_count_;
        if (m.in_radix) {
            --cached_block_count_;
            RadixNode& n = nodes_[static_cast<size_t>(m.radix_node_id)];
            const bool was_ev = is_evictable_leaf(n);
            const EvictKey old_key = evict_key_of(n);
            ++n.busy_blocks;
            sync_evictable(m.radix_node_id, was_ev, old_key);
        }
    }
    ++m.active_refs;
}

void PagedKVCacheManager::dec_block_ref_locked(int32_t blk) {
    BlockMeta& m = blocks_[static_cast<size_t>(blk)];
    assert(m.active_refs > 0);
    --m.active_refs;
    if (m.active_refs == 0) {
        --active_block_count_;
        if (m.in_radix) {
            ++cached_block_count_;
            RadixNode& n = nodes_[static_cast<size_t>(m.radix_node_id)];
            const bool was_ev = is_evictable_leaf(n);
            const EvictKey old_key = evict_key_of(n);
            --n.busy_blocks;
            assert(n.busy_blocks >= 0);
            sync_evictable(m.radix_node_id, was_ev, old_key);
        } else {
            free_blocks_.push_back(blk);
        }
    }
}

int32_t PagedKVCacheManager::find_child(const RadixNode& parent, uint64_t blk_hash,
                                        const int32_t* first_blk_tokens) const {
    const auto it = parent.children.find(blk_hash);
    if (it == parent.children.end()) return -1;
    for (int32_t cid : it->second) {
        const RadixNode& child = nodes_[static_cast<size_t>(cid)];
        if (child.alive && static_cast<int>(child.tokens.size()) >= cfg_.block_size &&
            std::memcmp(child.tokens.data(), first_blk_tokens,
                        static_cast<size_t>(cfg_.block_size) * sizeof(int32_t)) == 0)
            return cid;
    }
    return -1;
}

int32_t PagedKVCacheManager::alloc_node_id() {
    if (!free_node_ids_.empty()) {
        const int32_t id = free_node_ids_.back();
        free_node_ids_.pop_back();
        nodes_[static_cast<size_t>(id)] = RadixNode{};
        nodes_[static_cast<size_t>(id)].id = id;
        nodes_[static_cast<size_t>(id)].alive = true;
        ++live_radix_nodes_;
        return id;
    }
    const int32_t id = static_cast<int32_t>(nodes_.size());
    RadixNode n;
    n.id = id;
    n.alive = true;
    nodes_.push_back(std::move(n));
    ++live_radix_nodes_;
    return id;
}

int32_t PagedKVCacheManager::split_node_above(int32_t node_id, int32_t split_blocks) {
    assert(node_id > 0);
    const int B = cfg_.block_size;
    const int32_t top_id = alloc_node_id();
    RadixNode& bot = nodes_[static_cast<size_t>(node_id)];
    RadixNode& top = nodes_[static_cast<size_t>(top_id)];
    const int32_t parent_id = bot.parent_id;
    RadixNode& parent = nodes_[static_cast<size_t>(parent_id)];

    const bool bot_was_ev = is_evictable_leaf(bot);
    const EvictKey bot_old_key = evict_key_of(bot);

    const size_t split_toks = static_cast<size_t>(split_blocks) * static_cast<size_t>(B);
    top.parent_id = parent_id;
    top.first_block_hash = bot.first_block_hash;
    top.tokens.assign(bot.tokens.begin(), bot.tokens.begin() + static_cast<ptrdiff_t>(split_toks));
    top.blocks.assign(bot.blocks.begin(), bot.blocks.begin() + split_blocks);
    top.last_access_ts = bot.last_access_ts;
    top.access_freq = bot.access_freq;

    uint64_t h = parent.end_hash;
    for (int32_t b = 0; b < split_blocks; ++b)
        h = hash_block(h, top.tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(B), B);
    top.end_hash = h;

    top.busy_blocks = 0;
    for (int32_t blk : top.blocks) {
        blocks_[static_cast<size_t>(blk)].radix_node_id = top_id;
        if (blocks_[static_cast<size_t>(blk)].active_refs > 0) ++top.busy_blocks;
    }

    bot.tokens.erase(bot.tokens.begin(), bot.tokens.begin() + static_cast<ptrdiff_t>(split_toks));
    bot.blocks.erase(bot.blocks.begin(), bot.blocks.begin() + split_blocks);
    bot.first_block_hash = hash_block(top.end_hash, bot.tokens.data(), B);
    bot.parent_id = top_id;
    bot.busy_blocks = 0;
    for (int32_t blk : bot.blocks) {
        if (blocks_[static_cast<size_t>(blk)].active_refs > 0) ++bot.busy_blocks;
    }

    std::map<int64_t, BoundarySnapshot> bot_snaps;
    for (auto& [off, snap] : bot.snapshots) {
        if (off <= static_cast<int64_t>(split_toks)) top.snapshots.emplace(off, std::move(snap));
        else bot_snaps.emplace(off - static_cast<int64_t>(split_toks), std::move(snap));
    }
    bot.snapshots = std::move(bot_snaps);

    auto& sibs = parent.children[top.first_block_hash];
    for (int32_t& cid : sibs) {
        if (cid == node_id) {
            cid = top_id;
            break;
        }
    }
    top.children[bot.first_block_hash].push_back(node_id);

    sync_evictable(node_id, bot_was_ev, bot_old_key);
    return top_id;
}

bool PagedKVCacheManager::evict_one_leaf_locked() {
    if (evictable_leaves_.empty()) return false;
    const EvictKey victim_key = *evictable_leaves_.begin();
    evictable_leaves_.erase(evictable_leaves_.begin());

    RadixNode& leaf = nodes_[static_cast<size_t>(victim_key.node_id)];
    assert(is_evictable_leaf(leaf));
    const int32_t parent_id = leaf.parent_id;
    const uint64_t fhash = leaf.first_block_hash;

    for (int32_t blk : leaf.blocks) {
        BlockMeta& m = blocks_[static_cast<size_t>(blk)];
        assert(m.active_refs == 0 && m.in_radix && m.radix_node_id == leaf.id);
        m.in_radix = false;
        m.radix_node_id = -1;
        m.block_hash = 0;
        --cached_block_count_;
        free_blocks_.push_back(blk);
        ++evicted_blocks_;
    }

    for (const auto& [off, snap] : leaf.snapshots) {
        (void)off;
        snapshot_bytes_ -= snap.bytes();
        --snapshot_count_;
    }
    leaf.snapshots.clear();
    leaf.tokens.clear();
    leaf.blocks.clear();
    leaf.busy_blocks = 0;
    leaf.alive = false;
    free_node_ids_.push_back(leaf.id);
    --live_radix_nodes_;
    ++evictions_;

    if (parent_id >= 0) {
        RadixNode& parent = nodes_[static_cast<size_t>(parent_id)];
        const bool parent_was_ev = is_evictable_leaf(parent);
        const EvictKey parent_old_key = evict_key_of(parent);
        auto it = parent.children.find(fhash);
        if (it != parent.children.end()) {
            auto& vec = it->second;
            vec.erase(std::remove(vec.begin(), vec.end(), victim_key.node_id), vec.end());
            if (vec.empty()) parent.children.erase(it);
        }
        sync_evictable(parent_id, parent_was_ev, parent_old_key);
    }
    return true;
}

int32_t PagedKVCacheManager::pop_free_block_locked() {
    while (free_blocks_.empty()) {
        if (!evict_one_leaf_locked()) return -1;
    }
    const int32_t blk = free_blocks_.front();
    free_blocks_.pop_front();
    return blk;
}

void PagedKVCacheManager::enforce_snapshot_budget_locked() {
    if (cfg_.max_snapshot_bytes == 0) return;
    while (snapshot_bytes_ > cfg_.max_snapshot_bytes && snapshot_count_ > 1) {
        int32_t best_node = -1;
        int64_t best_off = -1;
        int best_tier = -1;
        uint64_t best_primary = UINT64_MAX;
        uint64_t best_secondary = UINT64_MAX;
        for (const RadixNode& n : nodes_) {
            if (!n.alive || n.id == 0 || n.snapshots.empty()) continue;
            const bool idle = (n.busy_blocks == 0);
            const bool shared_branch = (n.parent_id == 0 || n.children.size() > 1);
            const int tier = !idle ? 0 : (shared_branch ? 1 : (n.children.empty() ? 3 : 2));
            const EvictKey k = evict_key_of(n);
            const bool better = (best_node < 0) ||
                                (tier > best_tier) ||
                                (tier == best_tier &&
                                 (k.primary < best_primary ||
                                  (k.primary == best_primary && k.secondary < best_secondary)));
            if (better) {
                best_node = n.id;
                best_off = n.snapshots.begin()->first;
                best_tier = tier;
                best_primary = k.primary;
                best_secondary = k.secondary;
            }
        }
        if (best_node < 0) break;
        RadixNode& target = nodes_[static_cast<size_t>(best_node)];
        auto it = target.snapshots.find(best_off);
        if (it == target.snapshots.end()) break;
        snapshot_bytes_ -= it->second.bytes();
        --snapshot_count_;
        target.snapshots.erase(it);
    }
}

PrefixMatch PagedKVCacheManager::match_prefix(const int32_t* tokens, int64_t n_tokens, bool require_snapshot) {
    std::lock_guard<std::mutex> lk(mu_);
    PrefixMatch res;
    if (!cfg_.enable_prefix_cache || !tokens || n_tokens < cfg_.block_size) {
        if (n_tokens > 0) {
            total_prompt_tokens_ += static_cast<uint64_t>(n_tokens);
            ++prefix_misses_;
        }
        return res;
    }

    const int B = cfg_.block_size;
    total_prompt_tokens_ += static_cast<uint64_t>(n_tokens);
    int32_t cur = 0;
    int64_t pos = 0;
    uint64_t cur_hash = nodes_[0].end_hash;

    while (pos + B <= n_tokens) {
        const uint64_t bh = hash_block(cur_hash, tokens + pos, B);
        const int32_t cid = find_child(nodes_[static_cast<size_t>(cur)], bh, tokens + pos);
        if (cid < 0) break;
        const RadixNode& child = nodes_[static_cast<size_t>(cid)];
        const int32_t child_blks = static_cast<int32_t>(child.blocks.size());
        int32_t matched_blks = 0;
        while (matched_blks < child_blks && pos + static_cast<int64_t>(matched_blks + 1) * B <= n_tokens) {
            const int64_t off = static_cast<int64_t>(matched_blks) * B;
            if (std::memcmp(child.tokens.data() + off, tokens + pos + off,
                            static_cast<size_t>(B) * sizeof(int32_t)) != 0)
                break;
            ++matched_blks;
        }
        if (matched_blks == 0) break;

        for (int32_t b = 0; b < matched_blks; ++b) {
            res.block_ids.push_back(child.blocks[static_cast<size_t>(b)]);
            cur_hash = hash_block(cur_hash, tokens + pos + static_cast<int64_t>(b) * B, B);
        }
        const int64_t matched_in_child = static_cast<int64_t>(matched_blks) * B;
        for (const auto& [snap_off, snap] : child.snapshots) {
            if (snap_off <= matched_in_child && snap.payload) {
                res.resumable_tokens = pos + snap_off;
                res.resumable_node_id = cid;
                res.snapshot = snap;
            }
        }
        pos += matched_in_child;
        res.matched_tokens = pos;
        res.matched_node_id = cid;
        cur = cid;
        if (matched_blks < child_blks) break;
    }

    if (!require_snapshot) {
        res.resumable_tokens = res.matched_tokens;
        res.resumable_node_id = res.matched_node_id;
    }
    if (res.resumable_tokens > 0) {
        touch_node_path(res.resumable_node_id);
        ++prefix_hits_;
        prefix_hit_tokens_ += static_cast<uint64_t>(res.resumable_tokens);
    } else {
        ++prefix_misses_;
    }
    return res;
}

bool PagedKVCacheManager::has_snapshot(const int32_t* tokens, int64_t pos) const {
    std::lock_guard<std::mutex> lk(mu_);
    const int B = cfg_.block_size;
    if (!cfg_.enable_prefix_cache || !tokens || pos <= 0 || (pos % B) != 0) return false;
    int32_t cur = 0;
    int64_t done = 0;
    uint64_t cur_hash = nodes_[0].end_hash;
    while (done < pos) {
        const uint64_t bh = hash_block(cur_hash, tokens + done, B);
        const int32_t cid = find_child(nodes_[static_cast<size_t>(cur)], bh, tokens + done);
        if (cid < 0) return false;
        const RadixNode& child = nodes_[static_cast<size_t>(cid)];
        const int32_t child_blks = static_cast<int32_t>(child.blocks.size());
        const int32_t want_blks = static_cast<int32_t>((pos - done) / B);
        const int32_t take = std::min(child_blks, want_blks);
        for (int32_t b = 0; b < take; ++b) {
            const int64_t off = static_cast<int64_t>(b) * B;
            if (std::memcmp(child.tokens.data() + off, tokens + done + off,
                            static_cast<size_t>(B) * sizeof(int32_t)) != 0)
                return false;
            cur_hash = hash_block(cur_hash, tokens + done + off, B);
        }
        const int64_t take_toks = static_cast<int64_t>(take) * B;
        done += take_toks;
        if (done == pos) {
            auto it = child.snapshots.find(take_toks);
            return it != child.snapshots.end() && it->second.payload != nullptr;
        }
        cur = cid;
    }
    return false;
}

void PagedKVCacheManager::release_sequence_locked(int32_t seq_id) {
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) return;
    for (int32_t blk : it->second.block_table) dec_block_ref_locked(blk);
    seqs_.erase(it);
}

bool PagedKVCacheManager::attach_prefix(int32_t seq_id, const int32_t* tokens, int64_t prefix_tokens,
                                        std::vector<int32_t>& out_block_table) {
    std::lock_guard<std::mutex> lk(mu_);
    release_sequence_locked(seq_id);
    out_block_table.clear();
    if (!cfg_.enable_prefix_cache || !tokens || prefix_tokens <= 0) return true;

    const int B = cfg_.block_size;
    const int32_t want_blocks = static_cast<int32_t>(prefix_tokens / B);
    if (want_blocks <= 0) return true;

    int32_t cur = 0;
    int32_t done_blocks = 0;
    uint64_t cur_hash = nodes_[0].end_hash;
    std::vector<int32_t> blks;
    blks.reserve(static_cast<size_t>(want_blocks));

    while (done_blocks < want_blocks) {
        const int64_t pos = static_cast<int64_t>(done_blocks) * B;
        const uint64_t bh = hash_block(cur_hash, tokens + pos, B);
        const int32_t cid = find_child(nodes_[static_cast<size_t>(cur)], bh, tokens + pos);
        if (cid < 0) return false;

        const RadixNode& node = nodes_[static_cast<size_t>(cid)];
        const int32_t child_blks = static_cast<int32_t>(node.blocks.size());
        const int32_t take = std::min(child_blks, want_blocks - done_blocks);
        for (int32_t b = 0; b < take; ++b) {
            const int64_t off = static_cast<int64_t>(b) * B;
            if (std::memcmp(node.tokens.data() + off, tokens + pos + off,
                            static_cast<size_t>(B) * sizeof(int32_t)) != 0)
                return false;
            blks.push_back(node.blocks[static_cast<size_t>(b)]);
            cur_hash = hash_block(cur_hash, tokens + pos + off, B);
        }
        done_blocks += take;
        cur = cid;
    }

    SequenceEntry seq;
    seq.block_table = blks;
    seq.logical_tokens = static_cast<int64_t>(want_blocks) * B;
    seq.prefix_gen = ++clock_;
    for (int32_t blk : blks) inc_block_ref_locked(blk);
    touch_node_path(cur);

    out_block_table = seq.block_table;
    seqs_[seq_id] = std::move(seq);
    return true;
}

bool PagedKVCacheManager::allocate_slots(int32_t seq_id, int64_t target_positions, int64_t write_from,
                                         std::vector<CopyOnWriteOp>& out_cow_ops,
                                         std::vector<int32_t>& out_block_table) {
    std::lock_guard<std::mutex> lk(mu_);
    out_cow_ops.clear();
    SequenceEntry& seq = seqs_[seq_id];
    const int B = cfg_.block_size;
    const int32_t need_blocks = blocks_for(target_positions);
    const int32_t cur_blocks = static_cast<int32_t>(seq.block_table.size());
    const int32_t first_write_blk = write_from <= 0 ? 0 : static_cast<int32_t>(write_from / B);

    std::vector<int32_t> cow_logical_blks;
    for (int32_t lb = first_write_blk; lb < std::min(cur_blocks, need_blocks); ++lb) {
        const BlockMeta& m = blocks_[static_cast<size_t>(seq.block_table[static_cast<size_t>(lb)])];
        if (m.active_refs > 1 || m.in_radix) cow_logical_blks.push_back(lb);
    }
    const int32_t new_tail = std::max(0, need_blocks - cur_blocks);
    const int32_t total_needed = new_tail + static_cast<int32_t>(cow_logical_blks.size());

    if (total_needed == 0) {
        if (target_positions > seq.logical_tokens) seq.logical_tokens = target_positions;
        out_block_table = seq.block_table;
        return true;
    }

    std::vector<int32_t> fresh;
    fresh.reserve(static_cast<size_t>(total_needed));
    for (int32_t i = 0; i < total_needed; ++i) {
        const int32_t blk = pop_free_block_locked();
        if (blk < 0) {
            for (int32_t b : fresh) free_blocks_.push_front(b);
            out_block_table = seq.block_table;
            return false;
        }
        fresh.push_back(blk);
    }

    size_t fi = 0;
    for (int32_t lb : cow_logical_blks) {
        const int32_t old_blk = seq.block_table[static_cast<size_t>(lb)];
        const int32_t new_blk = fresh[fi++];
        dec_block_ref_locked(old_blk);
        inc_block_ref_locked(new_blk);
        seq.block_table[static_cast<size_t>(lb)] = new_blk;
        out_cow_ops.push_back({old_blk, new_blk});
        ++cow_copies_;
        ++seq.prefix_gen;
    }

    for (int32_t i = 0; i < new_tail; ++i) {
        const int32_t new_blk = fresh[fi++];
        inc_block_ref_locked(new_blk);
        seq.block_table.push_back(new_blk);
    }

    if (target_positions > seq.logical_tokens) seq.logical_tokens = target_positions;
    out_block_table = seq.block_table;
    return true;
}

bool PagedKVCacheManager::allocate_slots(int32_t seq_id, int64_t target_positions,
                                         std::vector<CopyOnWriteOp>& out_cow_ops,
                                         std::vector<int32_t>& out_block_table) {
    int64_t wf = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(seq_id);
        if (it != seqs_.end()) wf = it->second.logical_tokens;
    }
    return allocate_slots(seq_id, target_positions, wf, out_cow_ops, out_block_table);
}

bool PagedKVCacheManager::cow_fork_sequence(int32_t src_seq_id, int32_t dst_seq_id, int64_t fork_tokens,
                                            std::vector<int32_t>& out_dst_block_table) {
    std::lock_guard<std::mutex> lk(mu_);
    out_dst_block_table.clear();
    if (!cfg_.enable_cow || src_seq_id == dst_seq_id) return false;
    auto sit = seqs_.find(src_seq_id);
    if (sit == seqs_.end()) return false;
    const int32_t want_blocks = blocks_for(fork_tokens);
    if (want_blocks > static_cast<int32_t>(sit->second.block_table.size())) return false;

    const std::vector<int32_t> inherited(sit->second.block_table.begin(),
                                         sit->second.block_table.begin() + want_blocks);
    release_sequence_locked(dst_seq_id);

    SequenceEntry dst;
    dst.block_table = inherited;
    dst.logical_tokens = fork_tokens;
    dst.prefix_gen = ++clock_;
    for (int32_t blk : dst.block_table) inc_block_ref_locked(blk);

    ++cow_forks_;
    out_dst_block_table = dst.block_table;
    seqs_[dst_seq_id] = std::move(dst);
    return true;
}

void PagedKVCacheManager::commit_prefix(int32_t seq_id, const int32_t* tokens, int64_t n_tokens,
                                        const BoundarySnapshot* snapshot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.enable_prefix_cache || !tokens) return;
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) return;
    SequenceEntry& seq = it->second;
    const int B = cfg_.block_size;
    const int32_t full_blocks = static_cast<int32_t>(n_tokens / B);
    if (full_blocks <= 0 || full_blocks > static_cast<int32_t>(seq.block_table.size())) return;

    int32_t cur = 0;
    int32_t done_blocks = 0;
    uint64_t cur_hash = nodes_[0].end_hash;
    bool mutated_bt = false;

    while (done_blocks < full_blocks) {
        const int64_t pos = static_cast<int64_t>(done_blocks) * B;
        const uint64_t bh = hash_block(cur_hash, tokens + pos, B);
        int32_t cid = find_child(nodes_[static_cast<size_t>(cur)], bh, tokens + pos);
        if (cid < 0) {
            int32_t rem = full_blocks - done_blocks;
            for (int32_t b = 0; b < rem; ++b) {
                if (blocks_[static_cast<size_t>(seq.block_table[static_cast<size_t>(done_blocks + b)])].in_radix) {
                    rem = b;
                    break;
                }
            }
            if (rem <= 0) break;

            const int32_t nid = alloc_node_id();
            RadixNode& parent = nodes_[static_cast<size_t>(cur)];
            const bool parent_was_ev = is_evictable_leaf(parent);
            const EvictKey parent_old_key = evict_key_of(parent);

            RadixNode& node = nodes_[static_cast<size_t>(nid)];
            node.parent_id = cur;
            node.first_block_hash = bh;
            node.tokens.assign(tokens + pos, tokens + static_cast<int64_t>(done_blocks + rem) * B);
            node.blocks.reserve(static_cast<size_t>(rem));
            node.busy_blocks = 0;
            uint64_t h = cur_hash;
            for (int32_t b = 0; b < rem; ++b) {
                const int32_t lb = done_blocks + b;
                const int32_t phys = seq.block_table[static_cast<size_t>(lb)];
                h = hash_block(h, tokens + static_cast<int64_t>(lb) * B, B);
                BlockMeta& m = blocks_[static_cast<size_t>(phys)];
                m.in_radix = true;
                m.radix_node_id = nid;
                m.block_hash = h;
                if (m.active_refs > 0) ++node.busy_blocks;
                else ++cached_block_count_;
                node.blocks.push_back(phys);
            }
            node.end_hash = h;
            node.last_access_ts = ++clock_;
            node.access_freq = 1;
            parent.children[bh].push_back(nid);
            sync_evictable(cur, parent_was_ev, parent_old_key);
            sync_evictable(nid, false, {});
            cur = nid;
            cur_hash = h;
            done_blocks += rem;
            break;
        }

        const int32_t child_blks = static_cast<int32_t>(nodes_[static_cast<size_t>(cid)].blocks.size());
        const int32_t max_check = std::min(child_blks, full_blocks - done_blocks);
        int32_t matched = 0;
        while (matched < max_check) {
            const int64_t off = static_cast<int64_t>(matched) * B;
            if (std::memcmp(nodes_[static_cast<size_t>(cid)].tokens.data() + off, tokens + pos + off,
                            static_cast<size_t>(B) * sizeof(int32_t)) != 0)
                break;
            ++matched;
        }
        assert(matched >= 1);
        if (matched < child_blks) cid = split_node_above(cid, matched);

        RadixNode& node = nodes_[static_cast<size_t>(cid)];
        for (int32_t b = 0; b < matched; ++b) {
            const int32_t lb = done_blocks + b;
            const int32_t canon = node.blocks[static_cast<size_t>(b)];
            const int32_t mine = seq.block_table[static_cast<size_t>(lb)];
            if (mine != canon) {
                dec_block_ref_locked(mine);
                inc_block_ref_locked(canon);
                seq.block_table[static_cast<size_t>(lb)] = canon;
                ++dedup_blocks_;
                mutated_bt = true;
            }
        }
        cur_hash = node.end_hash;
        done_blocks += matched;
        cur = cid;
    }

    if (mutated_bt) ++seq.prefix_gen;
    if (cur > 0) touch_node_path(cur);

    const int64_t committed_toks = static_cast<int64_t>(done_blocks) * B;
    if (snapshot && snapshot->payload && snapshot->pos > 0 && snapshot->pos <= committed_toks &&
        (snapshot->pos % B) == 0 && cur > 0) {
        int32_t target_id = cur;
        int64_t depth_end = committed_toks;
        while (target_id > 0) {
            const int64_t node_len = static_cast<int64_t>(nodes_[static_cast<size_t>(target_id)].tokens.size());
            const int64_t depth_start = depth_end - node_len;
            if (snapshot->pos > depth_start && snapshot->pos <= depth_end) {
                const int64_t off = snapshot->pos - depth_start;
                RadixNode& tn = nodes_[static_cast<size_t>(target_id)];
                auto sit = tn.snapshots.find(off);
                if (sit != tn.snapshots.end()) {
                    snapshot_bytes_ -= sit->second.bytes();
                    sit->second = *snapshot;
                    snapshot_bytes_ += sit->second.bytes();
                } else {
                    tn.snapshots.emplace(off, *snapshot);
                    snapshot_bytes_ += snapshot->bytes();
                    ++snapshot_count_;
                }
                if (tn.parent_id != 0 && tn.children.empty()) {
                    for (auto s_it = tn.snapshots.begin(); s_it != tn.snapshots.end(); ) {
                        if (s_it->first < off) {
                            snapshot_bytes_ -= s_it->second.bytes();
                            --snapshot_count_;
                            s_it = tn.snapshots.erase(s_it);
                        } else {
                            ++s_it;
                        }
                    }
                }
                int32_t anc_id = tn.parent_id;
                while (anc_id > 0) {
                    RadixNode& anc = nodes_[static_cast<size_t>(anc_id)];
                    if (anc.parent_id == 0 || anc.children.size() > 1) break;
                    if (!anc.snapshots.empty()) {
                        for (const auto& [soff, sdat] : anc.snapshots) {
                            (void)soff;
                            snapshot_bytes_ -= sdat.bytes();
                            --snapshot_count_;
                        }
                        anc.snapshots.clear();
                    }
                    anc_id = anc.parent_id;
                }
                enforce_snapshot_budget_locked();
                break;
            }
            depth_end = depth_start;
            target_id = nodes_[static_cast<size_t>(target_id)].parent_id;
        }
    }
}

void PagedKVCacheManager::trim_sequence(int32_t seq_id, int64_t keep_positions,
                                        std::vector<int32_t>& out_block_table) {
    std::lock_guard<std::mutex> lk(mu_);
    out_block_table.clear();
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) return;
    SequenceEntry& seq = it->second;
    const int32_t keep_blocks = blocks_for(keep_positions);
    while (static_cast<int32_t>(seq.block_table.size()) > keep_blocks) {
        const int32_t blk = seq.block_table.back();
        seq.block_table.pop_back();
        dec_block_ref_locked(blk);
    }
    seq.logical_tokens = std::min(seq.logical_tokens, keep_positions);
    ++seq.prefix_gen;
    out_block_table = seq.block_table;
}

void PagedKVCacheManager::release_sequence(int32_t seq_id) {
    std::lock_guard<std::mutex> lk(mu_);
    release_sequence_locked(seq_id);
}

std::vector<int32_t> PagedKVCacheManager::block_table(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = seqs_.find(seq_id);
    return it == seqs_.end() ? std::vector<int32_t>{} : it->second.block_table;
}

int64_t PagedKVCacheManager::sequence_tokens(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = seqs_.find(seq_id);
    return it == seqs_.end() ? 0 : it->second.logical_tokens;
}

uint64_t PagedKVCacheManager::sequence_prefix_gen(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = seqs_.find(seq_id);
    return it == seqs_.end() ? 0 : it->second.prefix_gen;
}

int32_t PagedKVCacheManager::available_blocks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<int32_t>(free_blocks_.size()) + cached_block_count_;
}

int32_t PagedKVCacheManager::evict_to_free(int32_t target_free_blocks) {
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t freed_before = static_cast<int32_t>(free_blocks_.size());
    while (static_cast<int32_t>(free_blocks_.size()) < target_free_blocks) {
        if (!evict_one_leaf_locked()) break;
    }
    return static_cast<int32_t>(free_blocks_.size()) - freed_before;
}

void PagedKVCacheManager::set_eviction_policy(PagedEvictionPolicy policy) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cfg_.eviction == policy) return;
    cfg_.eviction = policy;
    evictable_leaves_.clear();
    for (const RadixNode& n : nodes_) {
        if (is_evictable_leaf(n)) evictable_leaves_.insert(evict_key_of(n));
    }
}

PagedKvStats PagedKVCacheManager::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStats s;
    s.total_blocks = cfg_.num_blocks;
    s.free_blocks = static_cast<int32_t>(free_blocks_.size());
    s.active_blocks = active_block_count_;
    s.cached_blocks = cached_block_count_;
    s.radix_nodes = live_radix_nodes_;
    s.evictable_leaves = static_cast<int32_t>(evictable_leaves_.size());
    s.active_sequences = static_cast<int32_t>(seqs_.size());
    s.boundary_snapshots = snapshot_count_;
    s.snapshot_bytes = snapshot_bytes_;
    for (const BlockMeta& m : blocks_) {
        if (m.active_refs > 1) s.shared_block_refs += static_cast<uint64_t>(m.active_refs - 1);
    }
    s.prefix_hits = prefix_hits_;
    s.prefix_misses = prefix_misses_;
    s.prefix_hit_tokens = prefix_hit_tokens_;
    s.total_prompt_tokens = total_prompt_tokens_;
    s.cow_copies = cow_copies_;
    s.cow_forks = cow_forks_;
    s.evictions = evictions_;
    s.evicted_blocks = evicted_blocks_;
    s.dedup_blocks = dedup_blocks_;
    return s;
}

std::string PagedKVCacheManager::summary_line() const {
    const PagedKvStats s = stats();
    const double hit_pct = s.total_prompt_tokens > 0
                               ? 100.0 * static_cast<double>(s.prefix_hit_tokens) /
                                     static_cast<double>(s.total_prompt_tokens)
                               : 0.0;
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "cspeed-metal paged-kv(blk=%d %s): %d/%d active, %d cached, %d free, shared_refs=%llu, "
                  "prefix_hit=%.1f%% (%llu/%llu), cow=%llu, evict=%llu(%llu blks), snaps=%d(%.1fMiB)",
                  cfg_.block_size, paged_eviction_name(cfg_.eviction), s.active_blocks, s.total_blocks,
                  s.cached_blocks, s.free_blocks, static_cast<unsigned long long>(s.shared_block_refs), hit_pct,
                  static_cast<unsigned long long>(s.prefix_hits),
                  static_cast<unsigned long long>(s.prefix_hits + s.prefix_misses),
                  static_cast<unsigned long long>(s.cow_copies), static_cast<unsigned long long>(s.evictions),
                  static_cast<unsigned long long>(s.evicted_blocks), s.boundary_snapshots,
                  static_cast<double>(s.snapshot_bytes) / 1048576.0);
    return buf;
}

std::string PagedKVCacheManager::check_invariants() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (static_cast<int32_t>(free_blocks_.size()) + active_block_count_ + cached_block_count_ != cfg_.num_blocks)
        return "block conservation violated";

    std::vector<int32_t> expected_refs(static_cast<size_t>(cfg_.num_blocks), 0);
    for (const auto& [sid, seq] : seqs_) {
        for (int32_t blk : seq.block_table) {
            if (blk < 0 || blk >= cfg_.num_blocks) return "out-of-range block in seq " + std::to_string(sid);
            expected_refs[static_cast<size_t>(blk)] += 1;
        }
    }
    int32_t seen_active = 0, seen_cached = 0;
    for (int32_t i = 0; i < cfg_.num_blocks; ++i) {
        const BlockMeta& m = blocks_[static_cast<size_t>(i)];
        if (m.active_refs != expected_refs[static_cast<size_t>(i)])
            return "active_refs mismatch on block " + std::to_string(i);
        if (m.active_refs > 0) ++seen_active;
        else if (m.in_radix) ++seen_cached;
    }
    if (seen_active != active_block_count_) return "active_block_count_ mismatch";
    if (seen_cached != cached_block_count_) return "cached_block_count_ mismatch";

    size_t expected_leaves = 0;
    for (const RadixNode& n : nodes_) {
        if (!n.alive || n.id == 0) continue;
        int32_t expected_busy = 0;
        for (int32_t blk : n.blocks) {
            if (!blocks_[static_cast<size_t>(blk)].in_radix || blocks_[static_cast<size_t>(blk)].radix_node_id != n.id)
                return "block radix ownership mismatch on block " + std::to_string(blk);
            if (blocks_[static_cast<size_t>(blk)].active_refs > 0) ++expected_busy;
        }
        if (n.busy_blocks != expected_busy) return "busy_blocks mismatch on node " + std::to_string(n.id);
        if (is_evictable_leaf(n)) {
            ++expected_leaves;
            if (evictable_leaves_.find(evict_key_of(n)) == evictable_leaves_.end())
                return "evictable leaf missing from set: node " + std::to_string(n.id);
        }
    }
    if (expected_leaves != evictable_leaves_.size()) return "evictable_leaves_ size mismatch";
    return {};
}

}  // namespace cspeed_metal
