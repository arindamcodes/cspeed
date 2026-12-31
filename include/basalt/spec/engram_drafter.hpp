// include/basalt/spec/engram_drafter.hpp - Global L3-resident DeepSeek Engram-style multi-order N-gram draft table.
//
// Shared across all concurrent batch slots and experiences in host CPU RAM (~48 MiB, fits cleanly inside EPYC L3).
// Learns cross-request patterns (tool call schemas, experience handbooks, frequent assistant phrasing) in O(1) time
// (~0.2 us/token) and proposes/extends speculative drafts in ~0.3 us with zero GPU overhead and 100% lossless
// target-model verification.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::spec {

class GlobalEngramDrafter {
public:
    static constexpr int kOrders[5] = {8, 6, 4, 3, 2};

    struct Entry {
        uint64_t key = 0;
        int32_t tok0 = -1, tok1 = -1;
        uint16_t cnt0 = 0, cnt1 = 0;
        uint32_t last_seen = 0;
    };

    // Default: 2^21 entries = 48 MiB (fits completely inside 256 MiB EPYC L3 cache).
    explicit GlobalEngramDrafter(size_t pow2_entries = 1u << 21)
        : mask_(pow2_entries - 1), tab_(pow2_entries) {}

    size_t bytes() const { return tab_.size() * sizeof(Entry); }

    // Learn the single newest transition ending at `tokens[len - 1]` (called on every accepted token: ~0.2 us).
    void learn_tail(const int32_t* tokens, size_t len, uint16_t weight = 2) {
        if (len < 3) return;
        const size_t pos = len - 1;
        const int32_t next_tok = tokens[pos];
        ++clock_;
        for (int ord : kOrders) {
            if (pos < (size_t) ord) continue;
            upsert(hash_ngram(tokens + (pos - (size_t) ord), ord), next_tok, weight);
        }
    }

    // Learn transition from `hist[0..hist_len)` -> `next_tok` without mutating `hist` (~0.2 us).
    void learn_step(const int32_t* hist, size_t hist_len, int32_t next_tok, uint16_t weight = 2) {
        if (hist_len < 2) return;
        ++clock_;
        for (int ord : kOrders) {
            if (hist_len < (size_t) ord) continue;
            upsert(hash_ngram(hist + (hist_len - (size_t) ord), ord), next_tok, weight);
        }
    }

    // Learn a contiguous span (e.g. tail of an ingested prompt, capped to `max_tokens` to keep prefill overhead <0.2 ms).
    void learn_span(const int32_t* tokens, size_t len, uint16_t weight = 1, size_t max_tokens = 1024) {
        if (len < 3) return;
        const size_t start = len > max_tokens ? (len - max_tokens) : 2;
        for (size_t pos = std::max<size_t>(2, start); pos < len; ++pos) {
            const int32_t next_tok = tokens[pos];
            ++clock_;
            for (int ord : kOrders) {
                if (pos < (size_t) ord) continue;
                upsert(hash_ngram(tokens + (pos - (size_t) ord), ord), next_tok, weight);
            }
        }
    }

    // Roll out up to `max_k` tokens starting after `hist[0..hist_len)` + `extra[0..extra_len)`.
    int propose_after(const int32_t* hist, size_t hist_len, const int32_t* extra, size_t extra_len,
                      int max_k, int32_t* out, float min_conf = 0.65f, int min_order = 3,
                      int* first_order_out = nullptr) const {
        if (first_order_out) *first_order_out = 0;
        const size_t total = hist_len + extra_len;
        if (total < 2 || max_k <= 0) return 0;

        int32_t buf[64];
        const size_t keep = std::min<size_t>(total, 32);
        const size_t start = total - keep;
        for (size_t i = 0; i < keep; ++i) {
            const size_t idx = start + i;
            buf[i] = idx < hist_len ? hist[idx] : extra[idx - hist_len];
        }
        size_t cur_len = keep;
        int drafted = 0;
        for (int step = 0; step < max_k; ++step) {
            int32_t best_tok = -1;
            int matched_ord = 0;
            for (int ord : kOrders) {
                if (ord < min_order || cur_len < (size_t) ord) continue;
                const Entry* e = find_ro(hash_ngram(buf + (cur_len - (size_t) ord), ord));
                if (!e || e->tok0 < 0) continue;
                const uint32_t tot = (uint32_t) e->cnt0 + (uint32_t) e->cnt1;
                const float conf = tot > 0 ? (float) e->cnt0 / (float) tot : 0.0f;
                const bool trusted = (ord >= 4) ? (conf >= min_conf)
                                                : (e->cnt0 >= 2 && conf >= std::max(min_conf, 0.72f));
                if (trusted) {
                    best_tok = e->tok0;
                    matched_ord = ord;
                    break;
                }
            }
            if (best_tok < 0) break;
            if (step == 0 && first_order_out) *first_order_out = matched_ord;
            out[drafted++] = best_tok;
            if (cur_len < 64) buf[cur_len++] = best_tok;
            else {
                std::memmove(buf, buf + 1, 63 * sizeof(int32_t));
                buf[63] = best_tok;
            }
        }
        return drafted;
    }

private:
    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    }

    static inline uint64_t hash_ngram(const int32_t* p, int order) {
        uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t) order * 0xBF58476D1CE4E5B9ull;
        for (int i = 0; i < order; ++i) {
            h = mix64(h ^ (uint64_t) (uint32_t) p[i]) + (uint64_t) i * 0x94D049BB133111EBull;
        }
        return h | 1ull;
    }

    void upsert(uint64_t key, int32_t tok, uint16_t w) {
        size_t idx = key & mask_;
        size_t victim = idx;
        uint32_t oldest = UINT32_MAX;
        for (int p = 0; p < 8; ++p, idx = (idx + 1) & mask_) {
            Entry& e = tab_[idx];
            if (e.key == 0 || e.key == key) {
                if (e.key == 0) {
                    e.key = key;
                    e.tok0 = tok;
                    e.cnt0 = w;
                    e.tok1 = -1;
                    e.cnt1 = 0;
                } else if (e.tok0 == tok) {
                    e.cnt0 = (uint16_t) std::min<uint32_t>(60000, e.cnt0 + w);
                } else if (e.tok1 == tok) {
                    e.cnt1 = (uint16_t) std::min<uint32_t>(60000, e.cnt1 + w);
                    if (e.cnt1 > e.cnt0) {
                        std::swap(e.tok0, e.tok1);
                        std::swap(e.cnt0, e.cnt1);
                    }
                } else if (e.tok1 < 0 || w >= e.cnt1) {
                    e.tok1 = tok;
                    e.cnt1 = w;
                    if (e.cnt1 > e.cnt0) {
                        std::swap(e.tok0, e.tok1);
                        std::swap(e.cnt0, e.cnt1);
                    }
                }
                e.last_seen = clock_;
                return;
            }
            if (e.last_seen < oldest) {
                oldest = e.last_seen;
                victim = idx;
            }
        }
        tab_[victim] = Entry{key, tok, -1, w, 0, clock_};
    }

    const Entry* find_ro(uint64_t key) const {
        size_t idx = key & mask_;
        for (int p = 0; p < 8; ++p, idx = (idx + 1) & mask_) {
            const Entry& e = tab_[idx];
            if (e.key == key) return &e;
            if (e.key == 0) return nullptr;
        }
        return nullptr;
    }

    size_t mask_;
    std::vector<Entry> tab_;
    uint32_t clock_ = 0;
};

}  // namespace basalt::spec
