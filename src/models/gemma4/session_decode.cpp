// src/models/gemma4/session_decode.cpp - a Gemma 4 session's decode windows (its own and a batch's), the sampling calls
// on a window's rows, and the assistant drafter's drafts.
#include "models/gemma4/session_internal.hpp"

namespace basalt::models::gemma4 {

namespace {

// Clusters active segments by VMM shared_prefix_id_ and populates CascadePlan + per-layer pre-derived K/V pointers.
// `single_layer < 0`: populates [n_layers * kMaxCascadeGroups] (main decode batch).
// `single_layer >= 0`: populates [kMaxCascadeGroups] for that one source layer (batched drafter).
void build_cascade_plan(Gemma4Model& m, const Session* const* ss, const int* seg_row0, const int* seg_rows,
                        const int32_t* seg_min_pos, const int32_t* seg_max_pos, int n_segs, int n_head, int n_kv,
                        int single_layer, int swa_window, int swa_cap, int swa_G, CascadePlan& plan, const uint8_t** k_out,
                        const uint8_t** v_out, int& total_tiles, int& swa_tiles, int& prefix_splits, int& tail_splits,
                        bool& has_independent, uint64_t& prefix_hash) {
    plan = CascadePlan{};
    total_tiles = 0;
    swa_tiles = 0;
    prefix_splits = 0;
    tail_splits = 1;
    has_independent = false;
    prefix_hash = 14695981039346656037ull;
    const int n_layers = m.geo().n_layers;
    if (single_layer < 0) {
        std::fill(k_out, k_out + (size_t) n_layers * kMaxCascadeGroups, nullptr);
        std::fill(v_out, v_out + (size_t) n_layers * kMaxCascadeGroups, nullptr);
    } else {
        std::fill(k_out, k_out + kMaxCascadeGroups, nullptr);
        std::fill(v_out, v_out + kMaxCascadeGroups, nullptr);
    }
    if (m.kv_type() != KvType::F8 || n_segs <= 0 || n_kv <= 0) return;

    struct Cand {
        uint64_t pid = 0;
        int ref_seg = 0;
        int n_rows = 0;
        int64_t min_shared = std::numeric_limits<int64_t>::max();
        int32_t min_pos = std::numeric_limits<int32_t>::max();
        int32_t max_pos = 0;
        int segs[bk::kWindowSegsMax] = {};
        int n_segs = 0;
    };
    Cand cands[kMaxCascadeGroups];
    int n_cands = 0;

    for (int i = 0; i < n_segs; ++i) {
        const uint64_t pid = ss[i]->shared_prefix_id();
        const int64_t plen = ss[i]->shared_prefix_len();
        if (pid == 0 || plen < 256 || seg_min_pos[i] < 256) continue;
        int g = -1;
        for (int j = 0; j < n_cands; ++j)
            if (cands[j].pid == pid) {
                g = j;
                break;
            }
        if (g < 0) {
            if (n_cands >= kMaxCascadeGroups) continue;
            g = n_cands++;
            cands[g].pid = pid;
            cands[g].ref_seg = i;
        }
        cands[g].segs[cands[g].n_segs++] = i;
        cands[g].n_rows += seg_rows[i];
        cands[g].min_shared = std::min(cands[g].min_shared, plen);
        cands[g].min_pos = std::min(cands[g].min_pos, seg_min_pos[i]);
        cands[g].max_pos = std::max(cands[g].max_pos, seg_max_pos[i]);
    }
    if (n_cands == 0) return;

    const int G = n_head / n_kv;
    int row_cursor = 0;
    int tile_cursor = 0;
    int min_prefix_chunks = std::numeric_limits<int>::max();
    int max_tail = 1;
    int32_t grp_min_pos[kMaxCascadeGroups] = {};
    int32_t grp_max_pos[kMaxCascadeGroups] = {};
    {
        const std::lock_guard<std::mutex> lk(m.vram_prefix_mu());
        const auto& entries = m.vram_prefixes();
        for (int c = 0; c < n_cands; ++c) {
            const Cand& cd = cands[c];
            if (cd.n_rows < 2) continue;
            const Gemma4Model::VramPrefixEntry* found = nullptr;
            for (const auto& ent : entries)
                if (ent.prefix_id == cd.pid && !ent.cascade_kv.empty()) {
                    found = &ent;
                    break;
                }
            if (!found) continue;
            const int64_t avail_keys = found->cascade_kv[0].n_keys;
            const int32_t pkeys = (int32_t) (std::min<int64_t>({cd.min_shared, (int64_t) cd.min_pos, avail_keys}) & ~(int64_t) 31);
            if (pkeys < 256) continue;
            const int tiles = (cd.n_rows * G + kCascadeBM - 1) / kCascadeBM;
            if (tile_cursor + tiles > kMaxCascadeTiles) continue;
            const int gid = plan.n_groups;
            if (single_layer < 0) {
                for (const auto& fc : found->cascade_kv) {
                    if (fc.layer >= 0 && fc.layer < n_layers) {
                        k_out[(size_t) fc.layer * kMaxCascadeGroups + gid] = fc.k_i8;
                        v_out[(size_t) fc.layer * kMaxCascadeGroups + gid] = fc.v_t_fp8;
                    }
                }
            } else {
                bool ok_l = false;
                for (const auto& fc : found->cascade_kv) {
                    if (fc.layer == single_layer) {
                        k_out[gid] = fc.k_i8;
                        v_out[gid] = fc.v_t_fp8;
                        ok_l = (fc.k_i8 != nullptr && fc.v_t_fp8 != nullptr);
                        break;
                    }
                }
                if (!ok_l) continue;
            }
            plan.groups[gid] = {row_cursor, cd.n_rows, pkeys, cd.ref_seg};
            grp_min_pos[gid] = cd.min_pos;
            grp_max_pos[gid] = cd.max_pos;
            for (int k = 0; k < cd.n_segs; ++k) {
                const int seg = cd.segs[k];
                plan.seg_prefix_keys[seg] = pkeys;
                for (int r = 0; r < seg_rows[seg]; ++r) plan.row_ids[row_cursor++] = (int16_t) (seg_row0[seg] + r);
            }
            for (int t = 0; t < tiles; ++t) plan.tiles[tile_cursor++] = {(uint16_t) gid, (uint16_t) t};
            min_prefix_chunks = std::min(min_prefix_chunks, pkeys >> 5);
            max_tail = std::max(max_tail, cd.max_pos - pkeys + 1);
            prefix_hash = (prefix_hash ^ cd.pid) * 1099511628211ull;
            ++plan.n_groups;
        }
    }
    plan.total_tiles = tile_cursor;
    if (tile_cursor == 0) return;

    if (swa_window > 0 && swa_cap > swa_window && swa_G > 0 && plan.n_groups > 0) {
        bool swa_ok = true;
        int total_swa = 0;
        for (int gid = 0; gid < plan.n_groups; ++gid) {
            const int pkeys = plan.groups[gid].prefix_keys;
            const int k_lo_min = std::max(0, grp_min_pos[gid] - swa_window + 1);
            if (pkeys <= k_lo_min + 64 || (grp_max_pos[gid] - k_lo_min) >= swa_cap) {
                swa_ok = false;
                break;
            }
            total_swa += (plan.groups[gid].n_rows * swa_G + 15) / 16;
        }
        swa_tiles = swa_ok ? total_swa : 0;
    }

    for (int i = 0; i < n_segs; ++i)
        if (plan.seg_prefix_keys[i] == 0) {
            plan.has_independent = 1;
            has_independent = true;
            break;
        }
    total_tiles = tile_cursor;
    const int base_ctas = std::max(1, total_tiles * n_kv);
    const int max_sp = std::min(kCascadePrefixSplitsMax, std::max(1, min_prefix_chunks));
    // Pick prefix_splits that maximizes wave efficiency on 188 SMs (>=94% full waves) with minimal merge cost.
    int best_sp = std::clamp(std::max(1, 376 / base_ctas), 1, max_sp);
    double best_eff = 0.0;
    const int hi_sp = std::min(max_sp, std::max(best_sp, (188 * 4) / base_ctas + 1));
    for (int sp = 1; sp <= hi_sp; ++sp) {
        const int tot = sp * base_ctas;
        const int waves = (tot + 187) / 188;
        const double eff = (double) tot / (double) (waves * 188);
        if (eff > best_eff + 0.02 && (min_prefix_chunks / sp) >= 32) {
            best_eff = eff;
            best_sp = sp;
            if (eff >= 0.94 && tot >= 188) break;
        }
    }
    prefix_splits = best_sp;
    tail_splits = max_tail <= 256 ? 1 : (max_tail <= 1024 ? 4 : (max_tail <= 4096 ? 8 : 16));
}

}  // namespace

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "gemma4: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "gemma4: the window runs past the context"};
    std::string err;
    if (!ensure_writable_from(r.pos, err)) return {model::Status::Error, "gemma4: " + err};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    batch_logits_ = nullptr;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "gemma4: " + err};
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        win_pos_ = r.pos + t0;
        win_rows_ = n;
        if (!want) {
            if (TierExperts* ex = m_.experts(); ex && ex->off_card() && !last && core::window_sync::host_sync(stream_) != cudaSuccess)
                return {model::Status::Error, "gemma4: the window failed"};
            continue;
        }
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "gemma4: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the window failed"};
    return {};
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_) {
        err = stale().message;
        return false;
    }
    if (!ensure_writable_from(r.pos, err)) return false;
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    if (TierExperts* ex = m_.experts(); ex && !ex->begin_window(v.stream, err)) return false;
    const bk::WindowSegs wsegs = v.w.device_segs();
    key.push_back((uint64_t) stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data(), &wsegs));

    bool seg_changed = ((int) sh_->last_seg_ss.size() != v.n);
    if (!seg_changed) {
        for (int i = 0; i < v.n; ++i)
            if (sh_->last_seg_ss[(size_t) i] != (const void*) v.ss[i]) {
                seg_changed = true;
                break;
            }
    }
    if (seg_changed) {
        for (int l = 0; l < g_.n_layers; ++l) {
            SegKv* dst = sh_->seg_kv_h + (size_t) l * bk::kWindowSegsMax;
            for (int i = 0; i < v.n; ++i) dst[i] = static_cast<const Session*>(v.ss[i])->caches_[(size_t) l];
        }
        cudaMemcpyAsync(sh_->seg_kv_d, sh_->seg_kv_h,
                        (size_t) g_.n_layers * bk::kWindowSegsMax * sizeof(SegKv),
                        cudaMemcpyHostToDevice, v.stream);
        sh_->last_seg_ss.resize((size_t) v.n);
        for (int i = 0; i < v.n; ++i) sh_->last_seg_ss[(size_t) i] = (const void*) v.ss[i];
    }
    // Build Multi-Family Cascade TC attention plan for full-attention and SWA layers (KvType::F8).
    uint64_t cascade_hash = 0;
    sh_->cascade_total_tiles = 0;
    sh_->cascade_swa_tiles = 0;
    if (sh_->cascade_h && sh_->cascade_d && m_.kv_type() == KvType::F8) {
        int full_l = -1, swa_l = -1;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (full_l < 0 && !g_.swa[(size_t) l] && g_.shape(l).one && g_.shape(l).hd == 512) full_l = l;
            if (swa_l < 0 && g_.swa[(size_t) l] && !g_.shape(l).one && g_.shape(l).hd == 256) swa_l = l;
        }
        if (full_l >= 0) {
            const Session* ss_ptrs[bk::kWindowSegsMax];
            int seg_row0[bk::kWindowSegsMax], seg_rows[bk::kWindowSegsMax];
            int32_t seg_min_pos[bk::kWindowSegsMax], seg_max_pos[bk::kWindowSegsMax];
            for (int i = 0; i < v.n; ++i) {
                ss_ptrs[i] = static_cast<const Session*>(v.ss[i]);
                seg_row0[i] = v.w.segs[(size_t) i].row0;
                seg_rows[i] = v.w.segs[(size_t) i].rows;
                seg_min_pos[i] = v.w.positions[(size_t) seg_row0[i]];
                seg_max_pos[i] = v.w.positions[(size_t) (seg_row0[i] + seg_rows[i] - 1)];
            }
            const LayerShape fs = g_.shape(full_l);
            const int swa_win = swa_l >= 0 ? g_.shape(swa_l).window : 0;
            const int swa_cap = swa_l >= 0 ? (int) caches_[(size_t) swa_l].cap : 0;
            const int swa_G = swa_l >= 0 ? g_.shape(swa_l).n_head / g_.shape(swa_l).n_kv : 0;
            build_cascade_plan(m_, ss_ptrs, seg_row0, seg_rows, seg_min_pos, seg_max_pos, v.n, fs.n_head, fs.n_kv, -1,
                               swa_win, swa_cap, swa_G, *sh_->cascade_h, sh_->cascade_k_i8.data(), sh_->cascade_v_t_fp8.data(),
                               sh_->cascade_total_tiles, sh_->cascade_swa_tiles, sh_->cascade_prefix_splits,
                               sh_->cascade_tail_splits, sh_->cascade_has_independent, cascade_hash);
            if (sh_->cascade_total_tiles > 0) {
                cudaMemcpyAsync(sh_->cascade_d, sh_->cascade_h, sizeof(CascadePlan), cudaMemcpyHostToDevice, v.stream);
            }
        }
    }
    int max_seg_rows = 1;
    for (int i = 0; i < v.n; ++i) max_seg_rows = std::max(max_seg_rows, v.w.segs[(size_t) i].rows);
    key.push_back((uint64_t) (batch_fused_greedy(v) ? 1 : 0));
    key.push_back((uint64_t) ((max_seg_rows + 7) / 8));
    // attn_cascade_seg_tail_kernel dispatches on max_seg_rows (kP=1/2/3 and max_seg_chunks); include it whenever
    // Cascade is active so graphs captured at smaller max_seg_rows never replay and skip trailing rows of a segment.
    key.push_back((uint64_t) (sh_->cascade_total_tiles > 0 ? max_seg_rows : 0));
    key.push_back((uint64_t) sh_->cascade_total_tiles);
    key.push_back((uint64_t) sh_->cascade_swa_tiles);
    key.push_back((uint64_t) sh_->cascade_prefix_splits);
    key.push_back((uint64_t) sh_->cascade_tail_splits);
    key.push_back((uint64_t) (sh_->cascade_has_independent ? 1 : 0));
    key.push_back(sh_->cascade_total_tiles > 0 ? cascade_hash : 0ull);
    ++sh_->logits_gen;
    sh_->batch_rows_checked = false;
    sh_->batch_rows_sampled = false;
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    view_ = &v;
    body(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos), sh_->blog, nullptr);
    view_ = nullptr;
    if (batch_fused_greedy(v)) {
        bk::SamplerParams gp;
        gp.greedy = true;
        gp.temperature = 0.f;
        bk::sample_tokens(sh_->blog, v.w.rows, g_.n_vocab, nullptr, 0, gp, sh_->pick_all_d, v.stream);
        if (cudaMemcpyAsync(sh_->pick_all_h, sh_->pick_all_d, (size_t) v.w.rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
    }
    return true;
}

void Session::batch_take(const model::BatchView& v, int i) {
    if (TierExperts* ex = m_.experts(); ex && i == 0) {   // once a window, after its launch
        ex->issue_copies();
        ex->end_window(v.w.rows, v.stream);
    }
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    head_rows_ = h;
    win_pos_ = r.pos;
    win_rows_ = r.n_tokens;
    if (tap_)
        cudaMemcpyAsync(tap_, sh_->xn + (size_t) sg.row0 * g_.n_embd, (size_t) sg.rows * g_.n_embd * 4, cudaMemcpyDeviceToDevice,
                        v.stream);
    if (h == 0) {
        batch_logits_ = nullptr;
        return;
    }
    batch_logits_ = sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V;
    logits_gen_ = sh_->logits_gen;
    if (r.logits) cudaMemcpyAsync(r.logits, batch_logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

bool Session::greedy_window(const model::BatchView& v) {
    for (int i = 0; i < v.n; ++i) {
        const model::DecodeRequest& r = v.reqs[i];
        if (static_cast<const Session*>(v.ss[i])->draws_.bias_on()) return false;
        if (!r.sampling) continue;
        if (!r.sampling->greedy && r.sampling->temperature > 0.f) return false;
        if (r.sampling->penalty_last_n > 0 && r.history != nullptr && r.history_len > 0) return false;
    }
    return true;
}

bool Session::batch_fused_greedy(const model::BatchView& v) {
    if (!greedy_window(v)) return false;
    for (int i = 0; i < v.n; ++i)
        if (v.reqs[i].logits != nullptr) return false;
    return true;
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    if (batch_fused_greedy(v)) {
        if (!draw_setup(v.reqs[i], 0, v.head[i], err, v.stream)) return nullptr;
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        return sh_->pick_all_h + (sg.row0 + sg.rows - v.head[i]);
    }
    if (greedy_window(v)) {
        if (!draw_setup(v.reqs[i], 0, v.head[i], err, v.stream)) return nullptr;
        if (!sh_->batch_rows_checked) {
            sh_->batch_rows_checked = true;
            bk::SamplerParams gp;
            gp.greedy = true;
            gp.temperature = 0.f;
            bk::sample_tokens(sh_->blog, v.w.rows, g_.n_vocab, nullptr, 0, gp, sh_->pick_all_d, v.stream);
            if (cudaMemcpyAsync(sh_->pick_all_h, sh_->pick_all_d, (size_t) v.w.rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
                err = "the pick failed";
                return nullptr;
            }
        }
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        return sh_->pick_all_h + (sg.row0 + sg.rows - v.head[i]);
    }
    if (!sh_->batch_rows_checked) {
        sh_->batch_rows_checked = true;
        sh_->batch_rows_sampled = false;
        bool eligible = true;
        for (int s = 0; s < v.n && eligible; ++s) {
            const auto& rs = v.reqs[s];
            const auto* ss = static_cast<const Session*>(v.ss[s]);
            if (ss->draws_.bias_on() || (rs.history != nullptr && rs.history_len > 0 && rs.sampling && rs.sampling->penalty_last_n > 0))
                eligible = false;
        }
        if (eligible) {
            sh_->batch_row_params.resize((size_t) v.w.rows);
            for (int s = 0; s < v.n; ++s) {
                const auto& rs = v.reqs[s];
                const auto& sg = v.w.segs[(size_t) s];
                bk::SamplerParams sp;
                if (rs.sampling) sp = *rs.sampling;
                else { sp.greedy = true; sp.temperature = 0.f; }
                sp.logit_bias = nullptr;
                for (int r = 0; r < sg.rows; ++r) {
                    bk::SamplerParams rp = sp;
                    rp.counter = sp.counter + (uint64_t) r;
                    sh_->batch_row_params[(size_t) (sg.row0 + r)] = rp;
                }
            }
            if (bk::sample_rows_supported(sh_->batch_row_params.data(), v.w.rows, g_.n_vocab, v.stream)) {
                bk::sample_rows_sorted(sh_->blog, v.w.rows, g_.n_vocab, nullptr, 0, sh_->batch_row_params.data(), sh_->pick_all_d, v.stream);
                if (cudaMemcpyAsync(sh_->pick_all_h, sh_->pick_all_d, (size_t) v.w.rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
                    err = "the pick failed";
                    return nullptr;
                }
                sh_->batch_rows_sampled = true;
            }
        }
    }
    if (sh_->batch_rows_sampled) {
        if (!draw_setup(v.reqs[i], 0, v.head[i], err, v.stream)) return nullptr;
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        return sh_->pick_all_h + (sg.row0 + sg.rows - v.head[i]);
    }
    return draw(v.reqs[i], 0, v.head[i], err, v.stream);
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "gemma4: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if ((batch_logits_ && logits_gen_ != sh_->logits_gen) || row < 0 || row >= head_rows_)
        return {model::Status::Error, "gemma4: the row is not in the last window"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e))
        return {model::Status::Error, "gemma4: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if ((batch_logits_ && logits_gen_ != sh_->logits_gen) || row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "gemma4: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "gemma4: the log probabilities failed"};
    return {};
}

// the KV format and the experts' placement (a community row reads both); a dense model has no expert to spill
std::string Session::info_words() const {
    const std::string kv = m_.kv_type() == KvType::F8 ? "kv=fp8" : "kv=fp16";
    core::ExpertTier* t = m_.tier();
    return t ? "expert_slots=" + std::to_string(t->gpu_slots()) + " expert_slots_primary=" + std::to_string(t->slots()) +
                   " ram_experts_mib=" + std::to_string(t->ram_bytes() >> 20) + " " + kv + " " + program::spill_words(t->spill())
             : kv + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes() + (m_.embedding_in_ram() ? 0 : m_.embedding_bytes())) +
                   " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.embedding_in_ram() ? m_.embedding_bytes() : 0) + " " +
                   program::spill_words({});   // dense: the weights on the card and the embedding in RAM, as the dense stack reports
}

// A dense pack's weights as the server's map: each layer's projection bytes, all on the one card (a pack with routed
// experts has none: its tier is the expert map's business).
bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (m_.tier() != nullptr || bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, std::vector<uint8_t>(bytes.size(), (uint8_t) core::ExpertHome::Vram), homes, routed);
    return true;
}

// SLEEP / WAKE: every weight stays on the card, so the session has nothing to lend: ok, no slots, SLEEP goes on to the
// driver.
model::Result Session::set_low_memory(bool, int64_t&) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the session stream failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if ((batch_logits_ && logits_gen_ != sh_->logits_gen) || row < 0 || row >= head_rows_)
        return {model::Status::Error, "gemma4: no logits for that row"};
    if (core::device_copy(out, active_logits() + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "gemma4: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    ds_.pending = 0;
    ds_.batch_slot = -1;
    if (!m_.drafter()) return {model::Status::NotImplemented, "gemma4: the pack has no drafter"};
    n = std::min(n, kRows - 1);
    if (n < 1 || pos < 1 || pos - 1 < win_pos_ || pos - 1 >= win_pos_ + win_rows_) return {};   // no state for the row before
    ds_.io_h[0] = (int32_t) pos;
    ds_.io_h[1] = (int32_t) pos - 1;
    ds_.io_h[2] = anchor;
    cudaMemcpyAsync(ds_.io, ds_.io_h, 3 * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.in + g_.n_embd, tap_ + (size_t) (pos - 1 - win_pos_) * g_.n_embd, (size_t) g_.n_embd * 4,
                    cudaMemcpyDeviceToDevice, stream_);
    std::string err;
    try {
        auto it = ds_.graphs.find(n);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "gemma4: the drafter: " + err};
        } else if (ds_.direct.insert(n).second) {
            draft_chain(n);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return {model::Status::Error, "gemma4: the drafter: " + err};
            draft_chain(n);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return {model::Status::Error, "gemma4: the drafter: " + err};
            ds_.graphs.emplace(n, std::move(gr));
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("gemma4: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(ds_.io_h + 3, ds_.io + 3, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    ds_.pending = n;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!m_.drafter()) return {model::Status::NotImplemented, "gemma4: the pack has no drafter"};
    if (ds_.pending == 0) return {};
    if (ds_.batch_slot >= 0) {
        Shared::BatchedDrafter& bd = sh_->bd;
        if (!bd.synced) {
            if (cudaEventSynchronize(bd.done_ev) != cudaSuccess)
                return {model::Status::Error, "gemma4: the batched drafter failed"};
            bd.synced = true;
        }
        n = std::min(ds_.pending, max_n);
        const int slot = ds_.batch_slot;
        const int stride = ds_.batch_stride;
        for (int j = 0; j < n; ++j) {
            ids[j] = bd.tok_h[(size_t) j * stride + slot];
            conf[j] = std::exp(bd.lp_h[((size_t) j * stride + slot) * bk::kLogprobStride]);
        }
        ds_.batch_slot = -1;
        ds_.pending = 0;
        return {};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the drafter failed"};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[3 + i];
        conf[i] = std::exp(ds_.lp_h[(size_t) i * bk::kLogprobStride]);
    }
    ds_.pending = 0;
    return {};
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                   const int* n, int count) {
    const DrafterWeights* dw = m_.drafter();
    if (!dw) return {model::Status::NotImplemented, "gemma4: the pack has no drafter"};
    Shared::BatchedDrafter& bd = sh_->bd;
    if (count <= 1 || bd.max_s <= 0 || !bd.stream || count > bd.max_s)
        return ModelSession::draft_batch(peers, anchors, pos, n, count);

    Session* act_ss[bk::kWindowSegsMax];
    int32_t act_anchors[bk::kWindowSegsMax];
    int32_t act_pos[bk::kWindowSegsMax];
    int32_t act_seen[bk::kWindowSegsMax];
    int act_n[bk::kWindowSegsMax];
    const float* act_taps[bk::kWindowSegsMax];
    int active = 0;
    int max_steps = 0;
    int64_t max_seen = 0;
    for (int i = 0; i < count; ++i) {
        auto* s = dynamic_cast<Session*>(peers[i]);
        if (!s || &s->m_ != &m_) return ModelSession::draft_batch(peers, anchors, pos, n, count);
        s->ds_.pending = 0;
        s->ds_.batch_slot = -1;
        const int want = std::min(n[i], kRows - 1);
        if (want < 1 || pos[i] < 1 || pos[i] - 1 < s->win_pos_ || pos[i] - 1 >= s->win_pos_ + s->win_rows_) continue;
        act_ss[active] = s;
        act_anchors[active] = anchors[i];
        act_pos[active] = (int32_t) pos[i];
        act_seen[active] = (int32_t) (pos[i] - 1);
        act_n[active] = want;
        act_taps[active] = s->tap_ + (size_t) (pos[i] - 1 - s->win_pos_) * g_.n_embd;
        max_steps = std::max(max_steps, want);
        max_seen = std::max<int64_t>(max_seen, pos[i] - 1);
        ++active;
    }
    if (active == 0) return {};
    if (active == 1) return act_ss[0]->draft_begin(act_anchors[0], act_pos[0], act_n[0]);

    if (!bd.synced) {
        if (cudaEventSynchronize(bd.done_ev) != cudaSuccess)
            return {model::Status::Error, "gemma4: the batched drafter failed"};
        bd.synced = true;
    }
    const cudaStream_t st = bd.stream;
    for (int i = 0; i < active; ++i) {
        cudaEventRecord(act_ss[i]->ready_ev_, act_ss[i]->stream_);
        cudaStreamWaitEvent(st, act_ss[i]->ready_ev_, 0);
    }

    for (int i = 0; i < active; ++i) {
        bd.pos_h[i] = act_pos[i];
        bd.seen_h[i] = act_seen[i];
        bd.anchor_h[i] = act_anchors[i];
        bd.tap_ptrs_h[i] = act_taps[i];
    }
    cudaMemcpyAsync(bd.pos_d, bd.pos_h, (size_t) active * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(bd.seen_d, bd.seen_h, (size_t) active * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(bd.tok_d, bd.anchor_h, (size_t) active * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(bd.tap_ptrs_d, bd.tap_ptrs_h, (size_t) active * sizeof(const float*), cudaMemcpyHostToDevice, st);

    if (bd.last_at_n != active) {
        bd.at_h->n = active;
        for (int i = 0; i <= active; ++i) bd.at_h->row0[i] = i;
        cudaMemcpyAsync(bd.at_d, bd.at_h, sizeof(bk::WindowSegs), cudaMemcpyHostToDevice, st);
        bd.last_at_n = active;
    }
    bool seg_changed = ((int) bd.last_ss.size() != active);
    if (!seg_changed) {
        for (int i = 0; i < active; ++i)
            if (bd.last_ss[(size_t) i] != (const void*) act_ss[i]) {
                seg_changed = true;
                break;
            }
    }
    if (seg_changed) {
        const size_t n_dl = dw->layers.size();
        for (size_t dl = 0; dl < n_dl; ++dl) {
            const int src = dw->layers[dl].source;
            SegKv* dst = bd.seg_kv_h + dl * bk::kWindowSegsMax;
            for (int i = 0; i < active; ++i) dst[i] = act_ss[i]->caches_[(size_t) src];
        }
        cudaMemcpyAsync(bd.seg_kv_d, bd.seg_kv_h, n_dl * bk::kWindowSegsMax * sizeof(SegKv), cudaMemcpyHostToDevice, st);
        bd.last_ss.resize((size_t) active);
        for (int i = 0; i < active; ++i) bd.last_ss[(size_t) i] = (const void*) act_ss[i];
    }

    // Build Cascade TC plan for the drafter's full-attention and SWA layers (reads main layer `w.source`'s pinned K/V!).
    uint64_t cascade_hash = 0;
    bd.cascade_total_tiles = 0;
    bd.cascade_swa_tiles = 0;
    if (bd.cascade_h && bd.cascade_d && m_.kv_type() == KvType::F8) {
        const DrafterLayer *full_dl = nullptr, *swa_dl = nullptr;
        for (const DrafterLayer& dl : dw->layers) {
            if (!full_dl && dl.sh.window == 0 && dl.sh.one && dl.sh.hd == 512) full_dl = &dl;
            if (!swa_dl && dl.sh.window > 0 && !dl.sh.one && dl.sh.hd == 256) swa_dl = &dl;
        }
        if (full_dl) {
            const Session* ss_const[bk::kWindowSegsMax];
            int seg_row0[bk::kWindowSegsMax], seg_rows[bk::kWindowSegsMax];
            for (int i = 0; i < active; ++i) {
                ss_const[i] = act_ss[i];
                seg_row0[i] = i;
                seg_rows[i] = 1;
            }
            const int swa_win = swa_dl ? swa_dl->sh.window : 0;
            const int swa_cap = swa_dl ? (int) act_ss[0]->caches_[(size_t) swa_dl->source].cap : 0;
            const int swa_G = swa_dl ? swa_dl->sh.n_head / swa_dl->sh.n_kv : 0;
            build_cascade_plan(m_, ss_const, seg_row0, seg_rows, act_seen, act_seen, active, full_dl->sh.n_head,
                               full_dl->sh.n_kv, full_dl->source, swa_win, swa_cap, swa_G, *bd.cascade_h, bd.cascade_k_i8,
                               bd.cascade_v_t_fp8, bd.cascade_total_tiles, bd.cascade_swa_tiles, bd.cascade_prefix_splits,
                               bd.cascade_tail_splits, bd.cascade_has_independent, cascade_hash);
            if (bd.cascade_total_tiles > 0)
                cudaMemcpyAsync(bd.cascade_d, bd.cascade_h, sizeof(CascadePlan), cudaMemcpyHostToDevice, st);
        }
    }

    const int64_t full_keys = full_keys_of(max_seen);
    model::GraphLru<core::CapturedGraph>::Key gkey = {
        (uint64_t) active,
        (uint64_t) max_steps,
        (uint64_t) full_keys,
        (uint64_t) bd.cascade_total_tiles,
        (uint64_t) bd.cascade_swa_tiles,
        (uint64_t) bd.cascade_prefix_splits,
        (uint64_t) bd.cascade_tail_splits,
        (uint64_t) (bd.cascade_has_independent ? 1 : 0),
        bd.cascade_total_tiles > 0 ? cascade_hash : 0ull,
    };
    std::string err;
    try {
        if (core::CapturedGraph* g = bd.graphs.find(gkey)) {
            if (!g->launch(st, err)) return {model::Status::Error, "gemma4: the batched drafter: " + err};
        } else if (bd.direct.insert(gkey).second) {
            draft_batch_chain(active, max_steps, full_keys);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(st, err)) return {model::Status::Error, "gemma4: the batched drafter: " + err};
            draft_batch_chain(active, max_steps, full_keys);
            if (!gr.end(st, err) || !gr.launch(st, err))
                return {model::Status::Error, "gemma4: the batched drafter: " + err};
            bd.graphs.insert(std::move(gkey), std::move(gr));
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("gemma4: the batched drafter: ") + e.what()};
    }

    cudaMemcpyAsync(bd.tok_h, bd.tok_d + active, (size_t) max_steps * (size_t) active * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(bd.lp_h, bd.lp, (size_t) max_steps * (size_t) active * bk::kLogprobStride * sizeof(float),
                    cudaMemcpyDeviceToHost, st);
    cudaEventRecord(bd.done_ev, st);
    bd.synced = false;
    bd.last_count = active;
    for (int i = 0; i < active; ++i) {
        act_ss[i]->ds_.pending = act_n[i];
        act_ss[i]->ds_.batch_slot = i;
        act_ss[i]->ds_.batch_stride = active;
    }
    return {};
}

}  // namespace basalt::models::gemma4
