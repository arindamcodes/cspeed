// tests/core/paged_kv_manager_test.cpp - unit & randomized fuzz tests for Modular MAX-style PagedKVCacheManager.
#include "basalt/core/paged_kv_manager.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void assert_invariants(const PagedKVCacheManager& mgr, const char* where) {
    const std::string err = mgr.check_invariants();
    if (!err.empty()) {
        std::fprintf(stderr, "INVARIANT FAIL (%s): %s\n", where, err.c_str());
        std::exit(1);
    }
}

std::vector<int32_t> make_tokens(int32_t seed_base, int len) {
    std::vector<int32_t> out((size_t) len);
    for (int i = 0; i < len; ++i) out[(size_t) i] = seed_base + i;
    return out;
}

BoundarySnapshot make_snapshot(int64_t pos, size_t bytes, uint8_t tag) {
    BoundarySnapshot s;
    s.pos = pos;
    s.payload = std::make_shared<std::vector<uint8_t>>(bytes, tag);
    return s;
}

void test_basic_prefix_sharing() {
    PagedKvConfig cfg;
    cfg.block_size = 4;
    cfg.num_blocks = 32;
    cfg.eviction = PagedEvictionPolicy::Lru;
    PagedKVCacheManager mgr(cfg);

    // 16-token system prompt (4 blocks) + 4-token user prompt = 20 tokens (5 blocks).
    auto sys = make_tokens(100, 16);
    auto p1 = sys;
    for (int i = 0; i < 4; ++i) p1.push_back(1000 + i);

    std::vector<CopyOnWriteOp> cow;
    std::vector<int32_t> bt1;
    check(mgr.allocate_slots(1, 20, 0, cow, bt1), "alloc seq 1");
    check(cow.empty(), "no cow on fresh alloc");
    check(bt1.size() == 5, "5 blocks for 20 tokens");

    auto snap16 = make_snapshot(16, 1024, 0xAB);
    mgr.commit_prefix(1, p1.data(), 16, &snap16);
    assert_invariants(mgr, "after commit 16");

    // 8 concurrent users arrive with the EXACT SAME 16-token system prompt + unique 4-token tails.
    for (int u = 2; u <= 9; ++u) {
        auto pu = sys;
        for (int i = 0; i < 4; ++i) pu.push_back(u * 1000 + i);
        auto m = mgr.match_prefix(pu.data(), (int64_t) pu.size(), /*require_snapshot=*/true);
        check(m.matched_tokens == 16, "matched 16 prefix tokens");
        check(m.resumable_tokens == 16, "resumable at snapshot 16");
        check(m.snapshot.payload && (*m.snapshot.payload)[0] == 0xAB, "snapshot payload matches");

        std::vector<int32_t> btu;
        check(mgr.attach_prefix(u, pu.data(), m.resumable_tokens, btu), "attach prefix");
        check(btu.size() == 4, "4 shared prefix blocks");
        for (int b = 0; b < 4; ++b) check(btu[(size_t) b] == bt1[(size_t) b], "zero-copy identical physical blocks");

        check(mgr.allocate_slots(u, 20, 16, cow, btu), "alloc tail block");
        check(cow.empty(), "appending past full block needs no cow");
        check(btu.size() == 5, "5 total blocks");
        check(btu[4] != bt1[4], "unique tail block");
        assert_invariants(mgr, "concurrent user attach");
    }

    // Total physical blocks used across 9 concurrent 20-token users:
    // 4 shared prefix blocks + 9 unique tail blocks = 13 blocks (vs 45 without sharing!).
    auto st = mgr.stats();
    check(st.active_blocks == 13, "only 13 physical blocks for 9 concurrent users");
    check(st.shared_block_refs == 4 * 8, "32 shared block refs saved");
    check(st.prefix_hits == 8, "8 prefix hits");

    for (int u = 1; u <= 9; ++u) mgr.release_sequence(u);
    assert_invariants(mgr, "after releasing all 9 users");
    st = mgr.stats();
    check(st.active_blocks == 0, "0 active blocks");
    check(st.cached_blocks == 4, "4 prefix blocks stay cached in radix trie");
    check(st.free_blocks == 28, "28 free blocks");
}

void test_cow_fork_and_mid_block_divergence() {
    PagedKvConfig cfg;
    cfg.block_size = 4;
    cfg.num_blocks = 16;
    PagedKVCacheManager mgr(cfg);

    std::vector<CopyOnWriteOp> cow;
    std::vector<int32_t> bt1, bt2;
    // Seq 1 has 10 tokens (blocks 0, 1 full; block 2 partially filled with 2 tokens).
    check(mgr.allocate_slots(1, 10, 0, cow, bt1), "alloc seq 1");
    check(bt1.size() == 3, "3 blocks for 10 tokens");

    // CoW fork seq 1 -> seq 2 at 10 tokens.
    check(mgr.cow_fork_sequence(1, 2, 10, bt2), "cow fork");
    check(bt2 == bt1, "zero-copy fork shares all 3 blocks");
    assert_invariants(mgr, "after cow fork");

    // Seq 2 appends token 10 (inside shared block 2) -> MUST trigger CoW on block 2 ONLY!
    check(mgr.allocate_slots(2, 11, 10, cow, bt2), "alloc on forked seq 2");
    check(cow.size() == 1, "exactly 1 cow op on shared partial block");
    check(cow[0].src_block == bt1[2] && cow[0].dst_block == bt2[2], "cow copied block 2");
    check(bt2[0] == bt1[0] && bt2[1] == bt1[1], "blocks 0 and 1 stay zero-copy shared");
    check(bt2[2] != bt1[2], "block 2 diverged cleanly");
    assert_invariants(mgr, "after cow write");

    // Seq 1 now has exclusive ref on bt1[2], so appending token 10 on seq 1 needs NO CoW!
    check(mgr.allocate_slots(1, 11, 10, cow, bt1), "alloc on seq 1 after seq 2 cow");
    check(cow.empty(), "seq 1 owns bt1[2] exclusively now");
    assert_invariants(mgr, "after seq 1 append");
}

void test_cascading_lru_vs_lfu_eviction() {
    // Pool of 8 blocks, block_size = 4.
    // Build a radix tree:
    //   Root -> SharedBase (2 blks: [0..7])
    //             ├── LeafA (2 blks: [8..15])   -- touched once, oldest
    //             └── LeafB (2 blks: [8..15]')  -- touched once, newer
    // First test LRU: LeafA evicted before LeafB; SharedBase evicted ONLY after both leaves!
    {
        PagedKvConfig cfg;
        cfg.block_size = 4;
        cfg.num_blocks = 8;
        cfg.eviction = PagedEvictionPolicy::Lru;
        PagedKVCacheManager mgr(cfg);

        auto base = make_tokens(1, 8);
        auto a = base; for (int i = 0; i < 8; ++i) a.push_back(100 + i);
        auto b = base; for (int i = 0; i < 8; ++i) b.push_back(200 + i);
        auto c = make_tokens(500, 16);

        std::vector<CopyOnWriteOp> cow;
        std::vector<int32_t> bt;
        check(mgr.allocate_slots(1, 16, 0, cow, bt), "alloc A");
        mgr.commit_prefix(1, a.data(), 16);
        mgr.release_sequence(1);

        // Attach base for B, alloc B's unique 2 blocks, commit, release.
        check(mgr.attach_prefix(2, b.data(), 8, bt), "attach base for B");
        check(mgr.allocate_slots(2, 16, 8, cow, bt), "alloc B tail");
        mgr.commit_prefix(2, b.data(), 16);
        mgr.release_sequence(2);
        assert_invariants(mgr, "lru tree built");

        // Now 6 blocks are cached (2 base + 2 LeafA + 2 LeafB), 2 free.
        // Request C needs 4 blocks -> must evict 2 blocks -> MUST evict LeafA (LRU), NOT LeafB or SharedBase!
        check(mgr.allocate_slots(3, 16, 0, cow, bt), "alloc C triggers LRU eviction");
        assert_invariants(mgr, "after LRU eviction");
        check(mgr.match_prefix(a.data(), 16).matched_tokens == 8, "LeafA evicted, SharedBase kept");
        check(mgr.match_prefix(b.data(), 16).matched_tokens == 16, "LeafB survived LRU eviction");

        // Request D needs 4 more blocks -> must evict LeafB (2 blks) AND then cascade-evict SharedBase (2 blks)!
        check(mgr.allocate_slots(4, 16, 0, cow, bt), "alloc D triggers cascading eviction");
        assert_invariants(mgr, "after cascading eviction");
        check(mgr.match_prefix(b.data(), 16).matched_tokens == 0, "LeafB and SharedBase cascade-evicted");
    }

    // Now test LFU: LeafA touched 5 times (older), LeafB touched 1 time (more recent) -> LFU MUST evict LeafB!
    {
        PagedKvConfig cfg;
        cfg.block_size = 4;
        cfg.num_blocks = 8;
        cfg.eviction = PagedEvictionPolicy::Lfu;
        PagedKVCacheManager mgr(cfg);

        auto base = make_tokens(1, 8);
        auto a = base; for (int i = 0; i < 8; ++i) a.push_back(100 + i);
        auto b = base; for (int i = 0; i < 8; ++i) b.push_back(200 + i);

        std::vector<CopyOnWriteOp> cow;
        std::vector<int32_t> bt;
        check(mgr.allocate_slots(1, 16, 0, cow, bt), "lfu alloc A");
        mgr.commit_prefix(1, a.data(), 16);
        mgr.release_sequence(1);

        // Hit LeafA 4 more times so its frequency is high.
        for (int k = 0; k < 4; ++k) {
            auto m = mgr.match_prefix(a.data(), 16);
            check(m.matched_tokens == 16, "lfu hit A");
        }

        // Insert LeafB MORE RECENTLY than LeafA, with lower frequency (1).
        check(mgr.attach_prefix(2, b.data(), 8, bt), "lfu attach base");
        check(mgr.allocate_slots(2, 16, 8, cow, bt), "lfu alloc B");
        mgr.commit_prefix(2, b.data(), 16);
        mgr.release_sequence(2);
        assert_invariants(mgr, "lfu tree built");

        // Allocate 4 blocks (only 2 free) -> LFU must evict LeafB despite LeafB being newer!
        check(mgr.allocate_slots(3, 16, 0, cow, bt), "lfu alloc C");
        assert_invariants(mgr, "after lfu eviction");
        check(mgr.match_prefix(a.data(), 16).matched_tokens == 16, "hot LeafA survived LFU eviction");
        check(mgr.match_prefix(b.data(), 16).matched_tokens == 8, "cold newer LeafB evicted by LFU");
    }
}

void test_dedup_and_snapshot_split() {
    PagedKvConfig cfg;
    cfg.block_size = 4;
    cfg.num_blocks = 32;
    cfg.max_snapshot_bytes = 2500;  // room for 2 snapshots of 1000 bytes
    PagedKVCacheManager mgr(cfg);

    auto p = make_tokens(1, 16);
    std::vector<CopyOnWriteOp> cow;
    std::vector<int32_t> bt1, bt2;

    // Two concurrent sequences prefill the exact same 16 tokens independently (race).
    check(mgr.allocate_slots(1, 16, 0, cow, bt1), "race seq 1");
    check(mgr.allocate_slots(2, 16, 0, cow, bt2), "race seq 2");

    auto snap8 = make_snapshot(8, 1000, 0x11);
    auto snap16 = make_snapshot(16, 1000, 0x22);
    mgr.commit_prefix(1, p.data(), 16, &snap16);
    mgr.commit_prefix(1, p.data(), 8, &snap8);
    mgr.commit_prefix(2, p.data(), 16);
    assert_invariants(mgr, "after dedup commit");

    auto st = mgr.stats();
    check(st.dedup_blocks == 4, "all 4 duplicate blocks deduplicated");
    check(mgr.block_table(1) == mgr.block_table(2), "seq 2 block table converged to canonical blocks");

    // Diverge at token 8 to force a radix split right at snap8!
    auto p3 = make_tokens(1, 8);
    for (int i = 0; i < 8; ++i) p3.push_back(900 + i);
    auto m = mgr.match_prefix(p3.data(), 16, /*require_snapshot=*/true);
    check(m.resumable_tokens == 8 && m.snapshot.payload && (*m.snapshot.payload)[0] == 0x11,
          "snapshot at pos 8 found before split");
    check(mgr.attach_prefix(3, p3.data(), 8, bt1), "attach split prefix");
    check(mgr.allocate_slots(3, 16, 8, cow, bt1), "alloc branch tail");
    auto snap3 = make_snapshot(16, 1000, 0x33);
    mgr.commit_prefix(3, p3.data(), 16, &snap3);
    assert_invariants(mgr, "after split with snapshots");

    // Snapshot budget (2500 B) should have evicted one snapshot cleanly (count <= 2).
    st = mgr.stats();
    check(st.snapshot_bytes <= 2500, "snapshot budget enforced");
}

void test_randomized_fuzz() {
    PagedKvConfig cfg;
    cfg.block_size = 4;
    cfg.num_blocks = 24;
    cfg.eviction = PagedEvictionPolicy::Lru;
    cfg.max_snapshot_bytes = 4096;
    PagedKVCacheManager mgr(cfg);

    std::mt19937 rng(42);
    const int kSeqs = 6;
    std::vector<std::vector<int32_t>> seq_toks(kSeqs);
    std::vector<bool> seq_live(kSeqs, false);

    // Pre-build a pool of shared prompt prefixes so radix branching/splitting/eviction gets heavily exercised.
    std::vector<std::vector<int32_t>> prefixes;
    for (int p = 0; p < 5; ++p) prefixes.push_back(make_tokens(p * 100 + 1, 4 * (1 + (p % 3))));

    for (int step = 0; step < 10000; ++step) {
        const int sid = (int) (rng() % kSeqs);
        const int op = (int) (rng() % 10);
        std::vector<CopyOnWriteOp> cow;
        std::vector<int32_t> bt;

        if (op <= 2) {
            // Start / attach + allocate a new prompt on sid.
            std::vector<int32_t> prompt = prefixes[rng() % prefixes.size()];
            const int extra = (int) (rng() % 16) + 1;
            for (int i = 0; i < extra; ++i) prompt.push_back((int32_t) (rng() % 8) + 5000);
            auto m = mgr.match_prefix(prompt.data(), (int64_t) prompt.size());
            if (m.matched_tokens > 0) {
                mgr.attach_prefix(sid, prompt.data(), m.matched_tokens, bt);
            } else {
                mgr.release_sequence(sid);
            }
            if (mgr.allocate_slots(sid, (int64_t) prompt.size(), m.matched_tokens, cow, bt)) {
                seq_toks[(size_t) sid] = std::move(prompt);
                seq_live[(size_t) sid] = true;
            } else {
                mgr.release_sequence(sid);
                seq_toks[(size_t) sid].clear();
                seq_live[(size_t) sid] = false;
            }
        } else if (op == 3 && seq_live[(size_t) sid]) {
            // Append decode tokens.
            const int64_t old_len = (int64_t) seq_toks[(size_t) sid].size();
            const int add = (int) (rng() % 6) + 1;
            if (mgr.allocate_slots(sid, old_len + add, old_len, cow, bt)) {
                for (int i = 0; i < add; ++i) seq_toks[(size_t) sid].push_back((int32_t) (rng() % 50) + 9000);
            }
        } else if (op == 4 && seq_live[(size_t) sid]) {
            // Commit prefix with optional snapshot.
            const int64_t len = (int64_t) seq_toks[(size_t) sid].size();
            const int64_t aligned = (len / 4) * 4;
            if (aligned > 0) {
                auto snap = make_snapshot(aligned, 512, (uint8_t) (step & 0xff));
                mgr.commit_prefix(sid, seq_toks[(size_t) sid].data(), len, (step & 1) ? &snap : nullptr);
            }
        } else if (op == 5 && seq_live[(size_t) sid]) {
            // CoW fork to another slot.
            const int dst = (int) (rng() % kSeqs);
            if (dst != sid && !seq_toks[(size_t) sid].empty()) {
                const int64_t fork_len = 1 + (int64_t) (rng() % seq_toks[(size_t) sid].size());
                if (mgr.cow_fork_sequence(sid, dst, fork_len, bt)) {
                    seq_toks[(size_t) dst].assign(seq_toks[(size_t) sid].begin(),
                                                  seq_toks[(size_t) sid].begin() + fork_len);
                    seq_live[(size_t) dst] = true;
                }
            }
        } else if (op == 6 && seq_live[(size_t) sid]) {
            // Trim sequence.
            const int64_t keep = (int64_t) (rng() % (seq_toks[(size_t) sid].size() + 1));
            mgr.trim_sequence(sid, keep, bt);
            seq_toks[(size_t) sid].resize((size_t) keep);
        } else if (op == 7) {
            // Release sequence.
            mgr.release_sequence(sid);
            seq_toks[(size_t) sid].clear();
            seq_live[(size_t) sid] = false;
        } else if (op == 8) {
            // Explicit eviction.
            mgr.evict_to_free((int32_t) (rng() % 12));
        } else if (op == 9) {
            // Toggle LRU/LFU policy at runtime.
            mgr.set_eviction_policy((step & 1) ? PagedEvictionPolicy::Lfu : PagedEvictionPolicy::Lru);
        }
        if (auto e = mgr.check_invariants(); !e.empty()) {
            std::fprintf(stderr, "INVARIANT FAIL step=%d op=%d sid=%d: %s\n", step, op, sid, e.c_str());
            std::exit(1);
        }
    }

    for (int sid = 0; sid < kSeqs; ++sid) mgr.release_sequence(sid);
    assert_invariants(mgr, "fuzz final");
    std::printf("fuzz stats: %s\n", mgr.summary_line().c_str());
}

void test_resident_chat_linear_snapshot_pruning() {
    PagedKvConfig cfg;
    cfg.block_size = 4;
    cfg.num_blocks = 1024;
    cfg.eviction = PagedEvictionPolicy::Lru;
    cfg.max_snapshot_bytes = 256ull * 1024;
    PagedKVCacheManager mgr(cfg);

    auto make_snap = [](int64_t pos) {
        BoundarySnapshot s;
        s.pos = pos;
        s.payload = std::make_shared<std::vector<uint8_t>>(1024, (uint8_t) (pos & 0xff));
        return s;
    };

    std::vector<int32_t> shared(16);
    for (int i = 0; i < 16; ++i) shared[(size_t) i] = 1000 + i;

    std::vector<CopyOnWriteOp> cow;
    std::vector<int32_t> bt;
    check(mgr.allocate_slots(0, 16, 0, cow, bt), "seed shared alloc");
    auto root_snap = make_snap(16);
    mgr.commit_prefix(0, shared.data(), 16, &root_snap);
    mgr.release_sequence(0);

    std::vector<std::vector<int32_t>> user_toks(140, shared);
    check(mgr.has_snapshot(shared.data(), 16), "has_snapshot detects root snapshot");
    check(!mgr.has_snapshot(shared.data(), 12), "has_snapshot false when no snapshot at offset");
    for (int turn = 1; turn <= 6; ++turn) {
        for (int u = 0; u < 140; ++u) {
            const int32_t seq_id = 100 + u;
            const int64_t prev_len = (int64_t) user_toks[(size_t) u].size();
            for (int k = 0; k < 4; ++k) user_toks[(size_t) u].push_back(100000 + u * 1000 + turn * 10 + k);
            const int64_t new_len = (int64_t) user_toks[(size_t) u].size();

            auto m = mgr.match_prefix(user_toks[(size_t) u].data(), new_len, /*require_snapshot=*/true);
            check(m.resumable_tokens == prev_len, "resident user resumes exact previous turn tip with 0 recompute");
            check(mgr.attach_prefix(seq_id, user_toks[(size_t) u].data(), m.resumable_tokens, bt), "attach resident");
            check(mgr.allocate_slots(seq_id, new_len, m.resumable_tokens, cow, bt), "grow resident turn");
            auto tip_snap = make_snap(new_len);
            mgr.commit_prefix(seq_id, user_toks[(size_t) u].data(), new_len, &tip_snap);
            check(mgr.has_snapshot(user_toks[(size_t) u].data(), new_len), "has_snapshot true after commit");
            mgr.release_sequence(seq_id);
        }
    }

    assert_invariants(mgr, "resident-140");
    auto st = mgr.stats();
    check(st.boundary_snapshots == 141, "linear snapshot pruning keeps exactly 1 root + 140 user tips");
    std::vector<int32_t> fresh = shared;
    fresh.push_back(999999); fresh.push_back(999998); fresh.push_back(999997); fresh.push_back(999996);
    auto mf = mgr.match_prefix(fresh.data(), (int64_t) fresh.size(), /*require_snapshot=*/true);
    check(mf.resumable_tokens == 16, "141st user still gets full shared root snapshot hit");
    std::printf("resident-140 test PASS: snapshots=%d (expected 141), blocks_cached=%d/%d\n",
                st.boundary_snapshots, st.cached_blocks, st.total_blocks);
}
}  // namespace

int main() {
    test_basic_prefix_sharing();
    test_cow_fork_and_mid_block_divergence();
    test_cascading_lru_vs_lfu_eviction();
    test_dedup_and_snapshot_split();
    test_randomized_fuzz();
        test_resident_chat_linear_snapshot_pruning();
    std::printf("ALL paged_kv_manager_test PASSED\n");
    return 0;
}
