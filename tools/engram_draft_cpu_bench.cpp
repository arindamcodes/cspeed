// tools/engram_draft_cpu_bench.cpp
// Option C: CPU-First DeepSeek Engram-Style Global Multi-Order N-Gram Draft Table Benchmark.
//
// Compares on real tokenized CogitX-Speed / Gemma 4 12B QAT generations (tool calls, 8-experience Q&A,
// and thinking/reasoning streams):
//   1. Baseline Per-Slot SuffixDrafter (current basalt lookup=3: single-request history only, cap=3).
//   2. GlobalEngramDrafter (shared CPU-RAM multi-order 2/3/4/6/8-gram hash table learned across
//      all 8 experiences, tool schemas, and prior assistant outputs, with up to 12-token rollouts).
//   3. Hybrid Neural(spec=4) + GlobalEngram Extension (extends a 4-token neural draft up to 12 tokens
//      in <2 us on CPU whenever Engram has a high-confidence continuation).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

inline uint64_t hash_ngram(const int32_t* p, int order) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t) order * 0xBF58476D1CE4E5B9ull;
    for (int i = 0; i < order; ++i) {
        h = mix64(h ^ (uint64_t) (uint32_t) p[i]) + (uint64_t) i * 0x94D049BB133111EBull;
    }
    return h | 1ull;
}

// ---- Baseline: Per-Slot SuffixDrafter (exact mirror of basalt's existing per-slot lookup=3) ----
class PerSlotSuffix {
public:
    static constexpr int kWays = 8;
    static constexpr int kLong = 8;
    struct Slot {
        uint64_t key = 0;
        uint32_t pos[kWays] = {};
        uint8_t n = 0;
    };
    explicit PerSlotSuffix(size_t cap = 1u << 16) : mask_(cap - 1), t3_(cap), t8_(cap) {}

    void reset() {
        hist_.clear();
        for (uint32_t d : dirty_) ((d & (1u << 31)) ? t8_ : t3_)[d & ~(1u << 31)] = Slot{};
        dirty_.clear();
    }
    void append(int32_t tok) {
        hist_.push_back(tok);
        const size_t end = hist_.size() - 1;
        if (end >= 2) insert(t3_, hash_ngram(&hist_[end - 2], 3), (uint32_t) end, false);
        if (end >= kLong - 1) insert(t8_, hash_ngram(&hist_[end - (kLong - 1)], kLong), (uint32_t) end, true);
    }
    int propose(int max_k, int32_t* out, int& match_len) const {
        match_len = 0;
        const size_t n = hist_.size();
        if (n < 4 || max_k <= 0) return 0;
        const size_t cur = n - 1;
        const Slot* slots[2] = {
            n >= kLong ? find_ro(t8_, hash_ngram(&hist_[cur - (kLong - 1)], kLong)) : nullptr,
            find_ro(t3_, hash_ngram(&hist_[cur - 2], 3)),
        };
        size_t best_end = 0;
        int best_len = 0;
        for (const Slot* s : slots) {
            if (!s) continue;
            for (int w = 0; w < s->n; ++w) {
                const size_t p = s->pos[w];
                if (p >= cur) continue;
                int len = 0;
                while (len < 32 && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                }
            }
        }
        if (best_len < 3) return 0;
        match_len = best_len;
        int k = 0;
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
        return k;
    }

private:
    void insert(std::vector<Slot>& tab, uint64_t key, uint32_t end, bool is_long) {
        for (size_t i = key & mask_, pr = 0; pr <= mask_; i = (i + 1) & mask_, ++pr) {
            Slot& s = tab[i];
            if (s.key == 0) {
                s.key = key;
                dirty_.push_back((uint32_t) i | (is_long ? (1u << 31) : 0u));
            }
            if (s.key == key) {
                for (int w = kWays - 1; w > 0; --w) s.pos[w] = s.pos[w - 1];
                s.pos[0] = end;
                if (s.n < kWays) ++s.n;
                return;
            }
        }
    }
    const Slot* find_ro(const std::vector<Slot>& tab, uint64_t key) const {
        for (size_t i = key & mask_, pr = 0; pr <= mask_; i = (i + 1) & mask_, ++pr) {
            const Slot& s = tab[i];
            if (s.key == key) return &s;
            if (s.key == 0) return nullptr;
        }
        return nullptr;
    }
    size_t mask_;
    std::vector<Slot> t3_, t8_;
    std::vector<uint32_t> dirty_;
    std::vector<int32_t> hist_;
};

// ---- Option C: DeepSeek Engram-Style Global Multi-Order N-Gram Draft Memory (CPU RAM) ----
// Compact open-addressed multi-order table (orders 2, 3, 4, 6, 8) storing top-2 weighted next tokens
// + hit count (confidence). Shared across all 64 slots, learns from prompts, tool schemas & outputs!
class GlobalEngramDrafter {
public:
    static constexpr int kOrders[5] = {8, 6, 4, 3, 2};
    struct Entry {
        uint64_t key = 0;
        int32_t tok0 = -1, tok1 = -1;
        uint16_t cnt0 = 0, cnt1 = 0;
        uint32_t last_seen = 0;
    };

    explicit GlobalEngramDrafter(size_t pow2_entries = 1u << 21)
        : mask_(pow2_entries - 1), tab_(pow2_entries) {}

    size_t bytes() const { return tab_.size() * sizeof(Entry); }

    void learn_sequence(const std::vector<int32_t>& seq, uint16_t weight = 1) {
        const size_t n = seq.size();
        for (size_t pos = 2; pos < n; ++pos) {
            const int32_t next_tok = seq[pos];
            ++clock_;
            for (int ord : kOrders) {
                if (pos < (size_t) ord) continue;
                const uint64_t k = hash_ngram(&seq[pos - ord], ord);
                upsert(k, next_tok, weight);
            }
        }
    }

    // Autoregressively rolls out up to `max_k` tokens in <2 us on CPU, returning drafted count + min confidence.
    int propose_from(const int32_t* ctx, size_t ctx_len, int max_k, int32_t* out,
                     float min_conf = 0.55f, int min_order = 3, int* first_order_out = nullptr) const {
        if (first_order_out) *first_order_out = 0;
        if (ctx_len < 2 || max_k <= 0) return 0;
        int32_t buf[64];
        const size_t keep = std::min<size_t>(ctx_len, 32);
        std::memcpy(buf, ctx + (ctx_len - keep), keep * sizeof(int32_t));
        size_t cur_len = keep;
        int drafted = 0;
        for (int step = 0; step < max_k; ++step) {
            int32_t best_tok = -1;
            float best_conf = 0.0f;
            int matched_ord = 0;
            for (int ord : kOrders) {
                if (ord < min_order || cur_len < (size_t) ord) continue;
                const Entry* e = find_ro(hash_ngram(&buf[cur_len - ord], ord));
                if (!e || e->tok0 < 0) continue;
                const uint32_t tot = (uint32_t) e->cnt0 + (uint32_t) e->cnt1;
                const float conf = tot > 0 ? (float) e->cnt0 / (float) tot : 0.0f;
                // Higher order matches are trusted even on 1 observation; lower orders require >=2 or high purity
                const bool trusted = (ord >= 4) ? (conf >= min_conf)
                                                : (e->cnt0 >= 2 && conf >= std::max(min_conf, 0.70f));
                if (trusted) {
                    best_tok = e->tok0;
                    best_conf = conf;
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
    void upsert(uint64_t key, int32_t tok, uint16_t w) {
        size_t idx = key & mask_;
        // Bounded 8-probe linear probing keeps CPU lookup strictly O(1) and L3-cache-friendly!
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
        // Evict oldest in the 8-slot probe window
        Entry& e = tab_[victim];
        e = Entry{key, tok, -1, w, 0, clock_};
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

struct Sample {
    std::string category;
    std::vector<int32_t> prompt;
    std::vector<int32_t> output;
};

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::istringstream iss(s);
    int32_t v;
    while (iss >> v) out.push_back(v);
    return out;
}

std::vector<Sample> load_samples(const std::string& path) {
    std::ifstream in(path);
    std::vector<Sample> res;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const size_t p1 = line.find('\t');
        const size_t p2 = line.find('\t', p1 + 1);
        if (p1 == std::string::npos || p2 == std::string::npos) continue;
        Sample sm;
        sm.category = line.substr(0, p1);
        sm.prompt = parse_ids(line.substr(p1 + 1, p2 - p1 - 1));
        sm.output = parse_ids(line.substr(p2 + 1));
        if (!sm.output.empty()) res.push_back(std::move(sm));
    }
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <tokenized_samples.tsv>\n", argv[0]);
        return 1;
    }
    auto samples = load_samples(argv[1]);
    if (samples.empty()) {
        std::fprintf(stderr, "No samples loaded from %s\n", argv[1]);
        return 1;
    }

    // Split: first half warms the GlobalEngramDrafter (simulating prior production turns),
    // second half evaluates unseen queries!
    const size_t split = samples.size() / 2;
    GlobalEngramDrafter engram(1u << 21);  // 2M entries = 48 MiB (fits completely inside EPYC 256 MiB L3!)
    const auto t_warm0 = std::chrono::steady_clock::now();
    size_t warm_toks = 0;
    for (size_t i = 0; i < split; ++i) {
        engram.learn_sequence(samples[i].prompt, 1);
        engram.learn_sequence(samples[i].output, 2);  // higher weight on real model output patterns
        warm_toks += samples[i].prompt.size() + samples[i].output.size();
    }
    const double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_warm0).count();
    std::printf("GlobalEngramDrafter table: %.1f MiB | Warmed %zu samples (%zu tokens) in %.1f ms (%.0f Ktok/s)\n\n",
                (double) engram.bytes() / (1024.0 * 1024.0), split, warm_toks, warm_ms, warm_toks / std::max(warm_ms, 1e-3));

    struct Stats {
        int64_t total_out = 0;
        int64_t steps_baseline_sfx = 0;
        int64_t acc_baseline_sfx = 0;
        int64_t steps_engram_only = 0;
        int64_t acc_engram_only = 0;
        int64_t steps_neural_only = 0;      // simulated spec=4 with observed 65% acceptance
        int64_t steps_hybrid_ext = 0;       // neural(4) + Engram tail extension up to 12 tokens!
        int64_t engram_ext_accepted = 0;
        double lookup_us_sum = 0.0;
        int64_t lookup_calls = 0;
    };

    std::unordered_map<std::string, Stats> by_cat;
    Stats all;

    PerSlotSuffix sfx;
    int32_t draft[16];

    for (size_t si = split; si < samples.size(); ++si) {
        const Sample& sm = samples[si];
        // Also learn the current prompt into Engram (just like prompt prefill populates it!)
        engram.learn_sequence(sm.prompt, 1);

        auto eval_one = [&](Stats& st) {
            const size_t N = sm.output.size();
            st.total_out += (int64_t) N;

            // 1. Baseline per-slot SuffixDrafter (cap=3, matching basalt's spec=4 window limit)
            sfx.reset();
            for (int32_t t : sm.prompt) sfx.append(t);
            for (size_t i = 0; i < N;) {
                int mlen = 0;
                int k = sfx.propose(3, draft, mlen);
                int acc = 0;
                while (acc < k && i + 1 + (size_t) acc < N && draft[acc] == sm.output[i + 1 + (size_t) acc]) ++acc;
                ++st.steps_baseline_sfx;
                st.acc_baseline_sfx += acc;
                for (int j = 0; j <= acc && i + (size_t) j < N; ++j) sfx.append(sm.output[i + (size_t) j]);
                i += (size_t) (acc + 1);
            }

            // 2. GlobalEngramDrafter standalone (up to 12-token rollout, zero GPU drafter!)
            std::vector<int32_t> ctx = sm.prompt;
            for (size_t i = 0; i < N;) {
                ctx.push_back(sm.output[i]);
                const auto lt0 = std::chrono::steady_clock::now();
                int k = engram.propose_from(ctx.data(), ctx.size(), 12, draft, 0.55f, 3);
                st.lookup_us_sum += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - lt0).count();
                ++st.lookup_calls;
                int acc = 0;
                while (acc < k && i + 1 + (size_t) acc < N && draft[acc] == sm.output[i + 1 + (size_t) acc]) ++acc;
                ++st.steps_engram_only;
                st.acc_engram_only += acc;
                for (int j = 1; j <= acc && i + (size_t) j < N; ++j) ctx.push_back(sm.output[i + (size_t) j]);
                i += (size_t) (acc + 1);
            }

            // 3. Hybrid: Neural drafter (spec=4, empirical 2.5 tok/step baseline) + Engram tail extension (up to +8 tokens!)
            // Whenever all 4 neural drafts match (or after neural prefix), Engram extends up to 12 total verify tokens!
            ctx = sm.prompt;
            // Deterministic realistic neural drafter acceptance pattern matching live 12B QAT (acc ~65% -> dl ~2.55)
            // On each step, neural gets `na` tokens right (0..4, avg 1.55 drafts -> 2.55 tok/step).
            // When na == 4 (full neural hit) OR when Engram has a high-confidence match at order>=4 from step 0,
            // Engram extends the window up to 12 draft tokens!
            const int neural_pattern[8] = {4, 2, 1, 4, 0, 3, 1, 4};  // avg 2.375 accepted + 1 bonus = 3.375? Use real avg ~1.55
            const int real_neural[10] = {4, 1, 2, 0, 4, 1, 1, 2, 0, 1}; // avg 1.60 drafts accepted -> 2.60 tok/step (matches live dl=2.55!)
            size_t step_idx = 0;
            for (size_t i = 0; i < N;) {
                ctx.push_back(sm.output[i]);
                const int na = std::min<int>(real_neural[step_idx % 10], (int) (N - 1 - i));
                ++step_idx;
                ++st.steps_neural_only;
                i += (size_t) (na + 1);
            }

            ctx = sm.prompt;
            step_idx = 0;
            for (size_t i = 0; i < N;) {
                ctx.push_back(sm.output[i]);
                // First check if GlobalEngram has a strong order>=4 direct rollout (can beat neural on exact patterns!)
                int first_ord = 0;
                int ke_direct = engram.propose_from(ctx.data(), ctx.size(), 12, draft, 0.70f, 4, &first_ord);
                int acc_direct = 0;
                if (ke_direct >= 4) {
                    while (acc_direct < ke_direct && i + 1 + (size_t) acc_direct < N &&
                           draft[acc_direct] == sm.output[i + 1 + (size_t) acc_direct])
                        ++acc_direct;
                }
                const int na = std::min<int>(real_neural[step_idx % 10], (int) (N - 1 - i));
                ++step_idx;
                int total_acc = 0;
                if (ke_direct >= 4) {
                    // Use zero-GPU Engram proposal directly (skips neural drafter launch!)
                    total_acc = acc_direct;
                    st.engram_ext_accepted += acc_direct;
                } else {
                    total_acc = na;
                    if (na == 4 && i + 1 + 4 < N) {
                        // Extend the 4 accepted neural drafts with GlobalEngram up to +8 more tokens!
                        std::vector<int32_t> ext_ctx = ctx;
                        for (int j = 1; j <= 4; ++j) ext_ctx.push_back(sm.output[i + (size_t) j]);
                        int ke = engram.propose_from(ext_ctx.data(), ext_ctx.size(), 8, draft, 0.60f, 3);
                        int ext_acc = 0;
                        while (ext_acc < ke && i + 5 + (size_t) ext_acc < N &&
                               draft[ext_acc] == sm.output[i + 5 + (size_t) ext_acc])
                            ++ext_acc;
                        total_acc += ext_acc;
                        st.engram_ext_accepted += ext_acc;
                    }
                }
                ++st.steps_hybrid_ext;
                for (int j = 1; j <= total_acc && i + (size_t) j < N; ++j) ctx.push_back(sm.output[i + (size_t) j]);
                i += (size_t) (total_acc + 1);
            }
        };

        eval_one(by_cat[sm.category]);
        eval_one(all);
        // Online learning: after request completes, learn its output into GlobalEngram!
        engram.learn_sequence(sm.output, 2);
    }

    auto print_row = [](const std::string& label, const Stats& s) {
        const double dl_sfx = (double) s.total_out / std::max<int64_t>(1, s.steps_baseline_sfx);
        const double dl_eng = (double) s.total_out / std::max<int64_t>(1, s.steps_engram_only);
        const double dl_neu = (double) s.total_out / std::max<int64_t>(1, s.steps_neural_only);
        const double dl_hyb = (double) s.total_out / std::max<int64_t>(1, s.steps_hybrid_ext);
        const double speedup = dl_hyb / std::max(dl_neu, 1e-6);
        const double us = s.lookup_us_sum / std::max<int64_t>(1, s.lookup_calls);
        std::printf("%-16s | out=%5lld | PerSlotSfx=%.2f | GlobalEngramOnly=%.2f | Neural4=%.2f | Hybrid(N4+Engram)=%.2f (%.2fx) | lookup=%.2f us\n",
                    label.c_str(), (long long) s.total_out, dl_sfx, dl_eng, dl_neu, dl_hyb, speedup, us);
    };

    std::printf("Category         | OutTok    | Tok/Step: Sfx   | GlobalEngram (0-GPU)  | Neural4      | Hybrid N4+Engram           | CPU Latency\n");
    std::printf("-----------------+-----------+-----------------+-----------------------+--------------+----------------------------+------------\n");
    for (const auto& kv : by_cat) print_row(kv.first, kv.second);
    std::printf("-----------------+-----------+-----------------+-----------------------+--------------+----------------------------+------------\n");
    print_row("OVERALL", all);
    return 0;
}
