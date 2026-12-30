// src/cascade_planner.cpp - Multi-family shared-prefix CascadePlan builder with prefix-gen caching.
#include "cspeed_metal/cascade_planner.hpp"

#include <algorithm>
#include <climits>
#include <cstring>

namespace cspeed_metal {

CascadePlanner::CascadePlanner(int32_t min_shared_tokens, int32_t tile_q)
    : min_shared_blks_(std::max(1, min_shared_tokens / kPagedKvBlockSize)),
      tile_q_(std::max(1, tile_q)) {}

int32_t CascadePlanner::build_plan(const std::vector<BatchSeqView>& seqs,
                                   uint32_t gqa_ratio,
                                   CascadePlan& out_plan,
                                   std::vector<int32_t>& out_flat_block_tables,
                                   uint32_t& out_max_blocks_per_seq) {
    std::memset(&out_plan, 0, sizeof(out_plan));
    const int32_t n = std::min<int32_t>(static_cast<int32_t>(seqs.size()), kMaxBatchSeqs);
    out_plan.total_seqs = n;
    for (int32_t i = 0; i < kMaxBatchSeqs; ++i) {
        out_plan.seq_to_group[i] = -1;
        out_plan.packed_row_to_seq[i] = i;
    }

    uint32_t max_blks = 1;
    for (int32_t i = 0; i < n; ++i) {
        max_blks = std::max<uint32_t>(max_blks, static_cast<uint32_t>(seqs[static_cast<size_t>(i)].block_table.size()));
    }
    out_max_blocks_per_seq = max_blks;
    out_flat_block_tables.assign(static_cast<size_t>(n) * max_blks, -1);
    for (int32_t i = 0; i < n; ++i) {
        const auto& bt = seqs[static_cast<size_t>(i)].block_table;
        out_plan.seq_bt_offset[i] = static_cast<int32_t>(static_cast<uint32_t>(i) * max_blks);
        out_plan.seq_total_keys[i] = seqs[static_cast<size_t>(i)].total_keys;
        if (!bt.empty()) {
            std::memcpy(out_flat_block_tables.data() + out_plan.seq_bt_offset[i],
                        bt.data(), bt.size() * sizeof(int32_t));
        }
    }

    if (n < 2) {
        out_plan.n_independent = n;
        return 0;
    }

    // Prefix-generation cache check (saves O(C^2 * blocks) comparisons on steady decode steps).
    bool changed = !clusters_valid_ || static_cast<int32_t>(last_seq_ids_.size()) != n;
    if (!changed) {
        for (int32_t i = 0; i < n; ++i) {
            if (last_seq_ids_[static_cast<size_t>(i)] != seqs[static_cast<size_t>(i)].seq_id ||
                last_prefix_gens_[static_cast<size_t>(i)] != seqs[static_cast<size_t>(i)].prefix_gen) {
                changed = true;
                break;
            }
        }
    }

    if (changed) {
        ++cache_misses_;
        cached_clusters_.clear();
        last_seq_ids_.resize(static_cast<size_t>(n));
        last_prefix_gens_.resize(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            last_seq_ids_[static_cast<size_t>(i)] = seqs[static_cast<size_t>(i)].seq_id;
            last_prefix_gens_[static_cast<size_t>(i)] = seqs[static_cast<size_t>(i)].prefix_gen;
        }

        struct Cluster {
            std::vector<int32_t> segs;
        };
        std::vector<Cluster> clusters;
        for (int32_t i = 0; i < n; ++i) {
            const auto& bt = seqs[static_cast<size_t>(i)].block_table;
            if (static_cast<int32_t>(bt.size()) < min_shared_blks_) continue;
            bool valid_head = true;
            for (int32_t b = 0; b < min_shared_blks_; ++b) {
                if (bt[static_cast<size_t>(b)] < 0) { valid_head = false; break; }
            }
            if (!valid_head) continue;

            int32_t found = -1;
            for (int32_t ci = 0; ci < static_cast<int32_t>(clusters.size()); ++ci) {
                const auto& ref_bt = seqs[static_cast<size_t>(clusters[static_cast<size_t>(ci)].segs[0])].block_table;
                if (std::memcmp(ref_bt.data(), bt.data(),
                                static_cast<size_t>(min_shared_blks_) * sizeof(int32_t)) == 0) {
                    found = ci;
                    break;
                }
            }
            if (found >= 0) {
                clusters[static_cast<size_t>(found)].segs.push_back(i);
            } else {
                clusters.push_back({{i}});
            }
        }

        for (const auto& c : clusters) {
            if (static_cast<int32_t>(cached_clusters_.size()) >= kMaxCascadeGroups) break;
            if (c.segs.size() < 2) continue;
            const int32_t ref_seg = c.segs[0];
            const auto& ref_bt = seqs[static_cast<size_t>(ref_seg)].block_table;
            int32_t common = static_cast<int32_t>(ref_bt.size());
            for (size_t k = 1; k < c.segs.size() && common > 0; ++k) {
                const auto& bt = seqs[static_cast<size_t>(c.segs[k])].block_table;
                common = std::min<int32_t>(common, static_cast<int32_t>(bt.size()));
                int32_t m = 0;
                while (m < common && ref_bt[static_cast<size_t>(m)] == bt[static_cast<size_t>(m)] &&
                       ref_bt[static_cast<size_t>(m)] >= 0) {
                    ++m;
                }
                common = m;
            }
            if (common < min_shared_blks_) continue;
            cached_clusters_.push_back({ref_seg, common, c.segs});
        }
        clusters_valid_ = true;
    } else {
        ++cache_hits_;
    }

    int32_t row_cursor = 0;
    int32_t total_tiles = 0;
    for (const auto& cc : cached_clusters_) {
        if (out_plan.n_groups >= kMaxCascadeGroups) break;
        int32_t min_keys = INT32_MAX;
        for (int32_t sg : cc.segs) {
            min_keys = std::min(min_keys, seqs[static_cast<size_t>(sg)].total_keys);
        }
        // Align shared prefix keys down to 32-key block boundary and keep at least 1 key in tail if possible
        const int32_t spk = (std::min(cc.common_blks * kPagedKvBlockSize, std::max(0, min_keys - 1))) & ~31;
        if (spk < min_shared_blks_ * kPagedKvBlockSize) continue;

        const int32_t grp_seqs = static_cast<int32_t>(cc.segs.size());
        const int32_t q_rows = grp_seqs * static_cast<int32_t>(gqa_ratio);
        const int32_t g_tiles = (q_rows + tile_q_ - 1) / tile_q_;
        if (total_tiles + g_tiles > kMaxCascadeTiles) continue;

        const int32_t gid = out_plan.n_groups++;
        out_plan.groups[gid] = {row_cursor, grp_seqs, cc.ref_seg, spk};
        out_plan.group_tile_offset[gid] = total_tiles;
        for (int32_t t = 0; t < g_tiles; ++t) {
            out_plan.tile_to_group[total_tiles + t] = gid;
            out_plan.tile_local_idx[total_tiles + t] = t;
        }
        total_tiles += g_tiles;

        for (int32_t sg : cc.segs) {
            out_plan.seq_to_group[sg] = gid;
            out_plan.seq_prefix_keys[sg] = spk;
            out_plan.packed_row_to_seq[row_cursor++] = sg;
        }
    }
    out_plan.group_tile_offset[out_plan.n_groups] = total_tiles;
    out_plan.total_tiles = total_tiles;

    int32_t indep = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (out_plan.seq_to_group[i] < 0) {
            out_plan.packed_row_to_seq[row_cursor++] = i;
            ++indep;
        }
    }
    out_plan.n_independent = indep;
    return out_plan.n_groups;
}

int32_t CascadePlanner::build_plan_from_manager(const PagedKVCacheManager& mgr,
                                                const std::vector<int32_t>& seq_ids,
                                                const std::vector<int32_t>& total_keys,
                                                uint32_t gqa_ratio,
                                                CascadePlan& out_plan,
                                                std::vector<int32_t>& out_flat_block_tables,
                                                uint32_t& out_max_blocks_per_seq) {
    std::vector<BatchSeqView> views;
    views.reserve(seq_ids.size());
    for (size_t i = 0; i < seq_ids.size(); ++i) {
        BatchSeqView v;
        v.seq_id = seq_ids[i];
        v.total_keys = i < total_keys.size() ? total_keys[i] : static_cast<int32_t>(mgr.sequence_tokens(seq_ids[i]));
        v.prefix_gen = mgr.sequence_prefix_gen(seq_ids[i]);
        v.block_table = mgr.block_table(seq_ids[i]);
        views.push_back(std::move(v));
    }
    return build_plan(views, gqa_ratio, out_plan, out_flat_block_tables, out_max_blocks_per_seq);
}

}  // namespace cspeed_metal
