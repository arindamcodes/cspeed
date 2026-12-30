// tests/test_paged_kv_fuzz.cpp
// 10,000-step randomized invariant fuzz test + 64-resident-user linear-branch snapshot pruning test
// + Multi-Family CascadePlanner validation for cspeed-metal.
#include "cspeed_metal/cascade_planner.hpp"
#include "cspeed_metal/paged_kv_manager.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <unordered_map>
#include <vector>

using namespace cspeed_metal;

static void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static void test_fuzz_10k() {
    PagedKvConfig cfg;
    cfg.block_size = 32;
    cfg.num_blocks = 256;
    cfg.eviction = PagedEvictionPolicy::Lru;
    cfg.max_snapshot_bytes = 2ull << 20;  // 2 MiB budget

    PagedKVCacheManager mgr(cfg);
    std::mt19937 rng(42);
    std::vector<std::vector<int32_t>> shared_prompts(4);
    for (int f = 0; f < 4; ++f) {
        shared_prompts[f].resize(256);
        for (int i = 0; i < 256; ++i) shared_prompts[f][i] = (f + 1) * 10000 + i;
    }

    std::unordered_map<int32_t, std::vector<int32_t>> active;
    int32_t next_sid = 1;

    for (int step = 0; step < 10000; ++step) {
        int op = static_cast<int>(rng() % 100);
        if (op < 30 && active.size() < 24) {
            int32_t sid = next_sid++;
            int fam = static_cast<int>(rng() % 4);
            std::vector<int32_t> toks = shared_prompts[fam];
            int extra = 32 + static_cast<int>(rng() % 160);
            for (int i = 0; i < extra; ++i) toks.push_back(static_cast<int32_t>(rng() % 32000));

            auto match = mgr.match_prefix(toks.data(), static_cast<int64_t>(toks.size()), false);
            std::vector<int32_t> bt;
            if (match.matched_tokens > 0) {
                bool ok = mgr.attach_prefix(sid, toks.data(), match.matched_tokens, bt);
                require(ok, "attach_prefix failed after match_prefix");
            }
            std::vector<CopyOnWriteOp> cow;
            if (mgr.allocate_slots(sid, static_cast<int64_t>(toks.size()), match.matched_tokens, cow, bt)) {
                BoundarySnapshot snap;
                snap.pos = (static_cast<int64_t>(toks.size()) / 32) * 32;
                snap.payload = std::make_shared<std::vector<uint8_t>>(4096, static_cast<uint8_t>(sid & 0xff));
                mgr.commit_prefix(sid, toks.data(), static_cast<int64_t>(toks.size()), &snap);
                active[sid] = std::move(toks);
            } else {
                mgr.release_sequence(sid);
            }
        } else if (op < 55 && !active.empty()) {
            auto it = active.begin();
            std::advance(it, rng() % active.size());
            int32_t sid = it->first;
            auto& toks = it->second;
            int add = 1 + static_cast<int>(rng() % 40);
            for (int i = 0; i < add; ++i) toks.push_back(static_cast<int32_t>(rng() % 32000));
            std::vector<CopyOnWriteOp> cow;
            std::vector<int32_t> bt;
            if (mgr.allocate_slots(sid, static_cast<int64_t>(toks.size()), cow, bt)) {
                if ((toks.size() % 32) < 8) {
                    mgr.commit_prefix(sid, toks.data(), static_cast<int64_t>(toks.size()));
                }
            } else {
                toks.resize(toks.size() - static_cast<size_t>(add));
            }
        } else if (op < 70 && !active.empty() && active.size() < 24) {
            auto it = active.begin();
            std::advance(it, rng() % active.size());
            int32_t src = it->first;
            int32_t dst = next_sid++;
            int64_t fork_pos = std::max<int64_t>(32, static_cast<int64_t>(it->second.size()) / 2);
            std::vector<int32_t> dst_bt;
            if (mgr.cow_fork_sequence(src, dst, fork_pos, dst_bt)) {
                active[dst] = std::vector<int32_t>(it->second.begin(), it->second.begin() + fork_pos);
            }
        } else if (op < 85 && !active.empty()) {
            auto it = active.begin();
            std::advance(it, rng() % active.size());
            int32_t sid = it->first;
            mgr.release_sequence(sid);
            active.erase(it);
        } else if (op < 95 && !active.empty()) {
            auto it = active.begin();
            std::advance(it, rng() % active.size());
            int32_t sid = it->first;
            int64_t keep = std::max<int64_t>(0, static_cast<int64_t>(it->second.size()) - 48);
            std::vector<int32_t> bt;
            mgr.trim_sequence(sid, keep, bt);
            it->second.resize(static_cast<size_t>(keep));
        } else {
            mgr.set_eviction_policy((step & 1) ? PagedEvictionPolicy::Lfu : PagedEvictionPolicy::Lru);
        }

        if ((step % 50) == 0) {
            std::string inv = mgr.check_invariants();
            if (!inv.empty()) {
                std::cerr << "Invariant failed at step " << step << ": " << inv << "\n";
                std::exit(1);
            }
        }
    }

    for (const auto& [sid, _] : active) mgr.release_sequence(sid);
    std::string inv = mgr.check_invariants();
    require(inv.empty(), inv.c_str());
    std::cout << "[PASS] 10K-step PagedKVCacheManager fuzz test: " << mgr.summary_line() << "\n";
}

static void test_64_resident_linear_pruning_and_cascade() {
    PagedKvConfig cfg;
    cfg.block_size = 32;
    cfg.num_blocks = 8192;
    cfg.max_snapshot_bytes = 64ull << 20;  // 64 MiB

    PagedKVCacheManager mgr(cfg);
    // 3 shared system-prompt families (512 tokens each) + 1 independent user
    std::vector<std::vector<int32_t>> fams(3);
    for (int f = 0; f < 3; ++f) {
        fams[f].resize(512);
        for (int i = 0; i < 512; ++i) fams[f][i] = (f + 1) * 100000 + i;
    }

    std::vector<int32_t> seq_ids;
    std::vector<int32_t> seq_lens;
    for (int u = 0; u < 16; ++u) {
        int32_t sid = 100 + u;
        std::vector<int32_t> toks;
        if (u < 7) toks = fams[0];
        else if (u < 11) toks = fams[1];
        else if (u < 15) toks = fams[2];
        else {
            toks.resize(512);
            for (int i = 0; i < 512; ++i) toks[i] = 999000 + i;
        }
        // Simulate 4 turns of sequential chat growth per user
        for (int turn = 0; turn < 4; ++turn) {
            for (int t = 0; t < 64; ++t) toks.push_back(500000 + u * 1000 + turn * 64 + t);
            auto m = mgr.match_prefix(toks.data(), static_cast<int64_t>(toks.size()), false);
            std::vector<int32_t> bt;
            if (turn == 0 && m.matched_tokens > 0) {
                require(mgr.attach_prefix(sid, toks.data(), m.matched_tokens, bt), "attach failed");
            }
            std::vector<CopyOnWriteOp> cow;
            require(mgr.allocate_slots(sid, static_cast<int64_t>(toks.size()), cow, bt), "alloc failed");
            BoundarySnapshot snap;
            snap.pos = (static_cast<int64_t>(toks.size()) / 32) * 32;
            snap.payload = std::make_shared<std::vector<uint8_t>>(16384, 0xAB);
            mgr.commit_prefix(sid, toks.data(), static_cast<int64_t>(toks.size()), &snap);
        }
        seq_ids.push_back(sid);
        seq_lens.push_back(static_cast<int32_t>(toks.size()));
    }

    auto st = mgr.stats();
    // Linear-branch pruning must prevent 16 * 4 = 64 snapshots from accumulating!
    require(st.boundary_snapshots <= 20, "linear-branch snapshot pruning did not bound snapshots");
    require(mgr.check_invariants().empty(), "invariants failed after 16-user 4-turn growth");

    // Verify Multi-Family CascadePlanner discovers 7+4+4 shared families + 1 independent user!
    CascadePlanner planner(256, 16);
    CascadePlan plan;
    std::vector<int32_t> flat_bt;
    uint32_t max_blks = 0;
    int32_t ng = planner.build_plan_from_manager(mgr, seq_ids, seq_lens, 8, plan, flat_bt, max_blks);
    require(ng == 3, "expected exactly 3 shared-prefix families (7+4+4)");
    require(plan.n_independent == 1, "expected exactly 1 independent user");
    for (int g = 0; g < ng; ++g) {
        require(plan.groups[g].shared_prefix_keys == 512, "expected 512 shared prefix keys per family");
    }
    // Second call must hit prefix-gen cluster cache
    int32_t ng2 = planner.build_plan_from_manager(mgr, seq_ids, seq_lens, 8, plan, flat_bt, max_blks);
    require(ng2 == 3 && planner.cluster_cache_hits() == 1, "expected CascadePlanner prefix-gen cache hit");

    std::cout << "[PASS] Mixed 7+4+4+1 multi-family cascade + linear snapshot pruning: "
              << "groups=" << ng << " indep=" << plan.n_independent
              << " snaps=" << st.boundary_snapshots << " (" << (st.snapshot_bytes / 1024) << " KiB)\n";
}

int main() {
    test_fuzz_10k();
    test_64_resident_linear_pruning_and_cascade();
    return 0;
}
