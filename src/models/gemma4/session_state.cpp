// src/models/gemma4/session_state.cpp - a Gemma 4 session's state out of the forward: the rings' checkpoints, the full
// layers' cells, the KV pool's growth and trim, and the expert counts.
#include "models/gemma4/session_internal.hpp"
#include "basalt/core/vmm.hpp"

namespace basalt::models::gemma4 {

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (g_.swa[(size_t) l]) {
            const SegKv c = (size_t) l < caches_.size() ? caches_[(size_t) l] : SegKv{};
            if (c.cs != 0) return (size_t) g_.shape(l).window * (size_t) c.cs;   // every ring in one range (running_state)
            n += 2 * (size_t) g_.shape(l).window * cell_bytes(l);
        }
    return n;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kChunk)
        return {model::Status::Error, "gemma4: the rings have moved on more than " + std::to_string(kChunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "gemma4: a checkpoint past the session's position"};
    bool rings_done = false;
    for (int l = 0; l < g_.n_layers; ++l)
        if (g_.swa[(size_t) l]) {
            // cells pos - window .. pos - 1 in ring order: a run to the ring's end, then its start (two pieces at every
            // position; the second is empty when the run does not wrap). Before the window fills, the cells of the
            // negative positions are ones a later row writes before it reads them. Rings side by side in one range (the
            // KV pool): the same two runs hold every window layer's cells.
            const SegKv& c = caches_[(size_t) l];
            if (c.cs != 0) {
                if (rings_done) continue;
                rings_done = true;
                uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
                if (pos < g_.shape(l).window) {   // (the ring maps only the positions held: cells 0 .. pos - 1)
                    st.regions.push_back({base, (size_t) pos * c.cs});
                    continue;
                }
                const int64_t w = g_.shape(l).window, first = ((pos - w) % c.cap + c.cap) % c.cap;
                const int64_t run = std::min(w, c.cap - first);
                st.regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
                st.regions.push_back({base, (size_t) (w - run) * c.cs});
                continue;
            }
            const int64_t w = g_.shape(l).window, first = ((pos - w) % c.cap + c.cap) % c.cap;
            const int64_t run = std::min(w, c.cap - first);
            const size_t cb = cell_bytes(l);
            for (void* base : {c.k, c.v}) {
                st.regions.push_back({(uint8_t*) base + (size_t) first * cb, (size_t) run * cb});
                st.regions.push_back({base, (size_t) (w - run) * cb});
            }
        }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    stale_ = false;
    return {};
}

size_t Session::cell_bytes(int l) const {
    const LayerShape s = g_.shape(l);
    return (size_t) s.n_kv * s.hd * kv_elem_bytes(m_.kv_type());
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += (g_.shape(l).one ? 1 : 2) * (size_t) positions * cell_bytes(l);
    return n;
}

// A full layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run (V alone when its keys
// are its values).
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "gemma4: positions past the context"};
    cudaStreamSynchronize(stream_);
    kv.clear();
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes(l);
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes(l);
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        if (!s.one) k.v.resize_for_overwrite(run);
        if (!down(caches_[(size_t) l].k, k.k) || (!s.one && !down(caches_[(size_t) l].v, k.v)))
            return {model::Status::Error, "gemma4: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "gemma4: positions past the context"};
    std::string uerr;
    if (!ensure_writable_from(0, uerr)) return {model::Status::Error, "gemma4: " + uerr};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    cudaStreamSynchronize(stream_);
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes(l);
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
            kv[i].head_dim != s.hd || kv[i].k.size() < run || (!s.one && kv[i].v.size() < run))
            return {model::Status::Error, "gemma4: a parked conversation has other caches"};
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes(l);
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        if (!up(caches_[(size_t) l].k, kv[i].k) || (!s.one && !up(caches_[(size_t) l].v, kv[i].v)))
            return {model::Status::Error, "gemma4: writing a cache back failed"};
        ++i;
    }
    return {};
}

model::Result Session::restore_cells_from(const std::vector<core::ConversationKv>& kv, int64_t from_pos, int64_t positions) {
    if (from_pos <= 0) return restore_cells(kv, positions);
    if (positions < 0 || from_pos > positions || positions > m_.context())
        return {model::Status::Error, "gemma4: positions past the context"};
    std::string uerr;
    // Keep [0, from_pos) VMM-shared (and shared_prefix_id_ / Cascade intact); only ensure [from_pos, positions) is writable.
    if (!ensure_writable_from(from_pos, uerr)) return {model::Status::Error, "gemma4: " + uerr};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    if (positions == from_pos) return {};
    cudaStreamSynchronize(stream_);
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t row = cell_bytes(l);
        const size_t run = (size_t) positions * row;
        const size_t skip = (size_t) from_pos * row;
        const size_t tail = run - skip;
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
            kv[i].head_dim != s.hd || kv[i].k.size() < run || (!s.one && kv[i].v.size() < run))
            return {model::Status::Error, "gemma4: a parked conversation has other caches"};
        const int64_t cs = caches_[(size_t) l].cs;
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(skip, tail, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        if (!up(caches_[(size_t) l].k, kv[i].k) || (!s.one && !up(caches_[(size_t) l].v, kv[i].v)))
            return {model::Status::Error, "gemma4: writing a cache tail back failed"};
        ++i;
    }
    return {};
}

bool Session::ensure_writable_from(int64_t pos, std::string& err) {
    if (pooled_.empty()) return true;
    const uint64_t cb = pooled_.full_cell_bytes();
    if (cb == 0 || (uint64_t) std::max<int64_t>(0, pos) * cb >= pooled_.full_shared_bytes()) return true;
    cudaStreamSynchronize(stream_);
    if (!pooled_.unshare_full_from(pos, m_.kv_pool(), err)) return false;
    if (pos <= 0) {
        shared_prefix_id_ = 0;
        shared_prefix_len_ = 0;
    } else if (pos < shared_prefix_len_) {
        shared_prefix_len_ = pos;
    }
    return true;
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    if (pooled_.empty() || positions < 1 || positions > m_.context()) return false;
    const auto* src = dynamic_cast<const Session*>(&from);
    return src != nullptr && &src->m_ == &m_ && !src->stale_ && !src->pooled_.empty() && src->pooled_.backed() >= positions;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    auto* src = dynamic_cast<Session*>(&from);
    if (!src || &src->m_ != &m_ || src->stale_) return {model::Status::Error, "gemma4: cannot copy cells from incompatible or stale session"};
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "gemma4: positions past the context"};
    cudaStreamSynchronize(src->stream_);
    cudaStreamSynchronize(stream_);
    std::string err;
    uint64_t shared_bytes = 0;
    const uint64_t full_cb = pooled_.full_cell_bytes();
    if (full_cb > 0 && positions >= 2) {
        shared_bytes = pooled_.share_full_prefix_from(src->pooled_, positions, m_.kv_pool(), err);
        err.clear();
    }
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    // Copy only the short unshared tail [shared_bytes, positions * full_cb) of the full-layer cache D2D.
    if (full_cb > 0) {
        const uint64_t total_bytes = (uint64_t) positions * full_cb;
        if (total_bytes > shared_bytes) {
            if (cudaMemcpyAsync(pooled_.full_base() + shared_bytes, src->pooled_.full_base() + shared_bytes,
                                (size_t) (total_bytes - shared_bytes), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return {model::Status::Error, "gemma4: D2D full-KV tail copy failed"};
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "gemma4: D2D cell copy sync failed"};
    if (shared_bytes > 0) {
        if (src->shared_prefix_id_ == 0 || src->shared_prefix_len_ > positions) {
            src->shared_prefix_id_ = m_.next_prefix_id();
            src->shared_prefix_len_ = positions;
        }
        shared_prefix_id_ = src->shared_prefix_id_;
        shared_prefix_len_ = std::min(src->shared_prefix_len_, positions);
    } else {
        shared_prefix_id_ = 0;
        shared_prefix_len_ = 0;
    }
    stale_ = false;
    return {};
}

bool Session::vram_prefix_enabled() const {
    return !pooled_.empty() && core::vmm::supported() && pooled_.full_cell_bytes() > 0;
}

int64_t Session::vram_prefix_match(const int32_t* tokens, int64_t n_tokens) {
    if (!vram_prefix_enabled() || !tokens || n_tokens < 1024) return 0;
    const std::lock_guard<std::mutex> lk(m_.vram_prefix_mu());
    int64_t best = 0;
    for (const auto& ent : m_.vram_prefixes()) {
        if (ent.positions <= best || ent.positions > n_tokens) continue;
        if (std::memcmp(ent.ids.data(), tokens, (size_t) ent.positions * sizeof(int32_t)) == 0)
            best = ent.positions;
    }
    return best;
}

void Session::vram_prefix_pin(const int32_t* tokens, int64_t n_tokens) {
    if (!vram_prefix_enabled() || stale_ || !tokens || n_tokens < 1024 || n_tokens > m_.context()) return;
    const uint64_t full_cb = pooled_.full_cell_bytes();
    if (full_cb == 0) return;
    {
        const std::lock_guard<std::mutex> lk(m_.vram_prefix_mu());
        for (auto& ent : m_.vram_prefixes()) {
            if (ent.positions == n_tokens && std::memcmp(ent.ids.data(), tokens, (size_t) n_tokens * sizeof(int32_t)) == 0) {
                ent.last_used = ++m_.vram_prefix_clock();
                shared_prefix_id_ = ent.prefix_id;
                shared_prefix_len_ = n_tokens;
                return;
            }
        }
    }
    cudaStreamSynchronize(stream_);
    std::string err;
    Gemma4Model::VramPrefixEntry ent;
    ent.positions = n_tokens;
    ent.pinned_bytes = pooled_.pin_full_prefix(n_tokens, ent.pinned_full, err);
    if (ent.pinned_bytes == 0 || ent.pinned_full.empty()) {
        basalt::log::warn("basalt gemma4", "vmm-cache: pin_full_prefix(%lld) skipped (%s)", (long long) n_tokens, err.c_str());
        return;
    }
    const uint64_t total_full = (uint64_t) n_tokens * full_cb;
    const size_t tail_bytes = total_full > ent.pinned_bytes ? (size_t) (total_full - ent.pinned_bytes) : 0;
    if (tail_bytes > 0) {
        if (cudaMalloc(&ent.tail_dev, tail_bytes) != cudaSuccess ||
            cudaMemcpyAsync(ent.tail_dev, pooled_.full_base() + ent.pinned_bytes, tail_bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        ent.tail_bytes = tail_bytes;
    }
    // Capture the SWA rings' active window cells at `n_tokens` directly into a compact VRAM buffer.
    core::RunningState rs;
    if (!running_state(n_tokens, true, rs).ok()) return;
    size_t rbytes = 0;
    for (const auto& rg : rs.regions) rbytes += rg.bytes;
    if (rbytes > 0) {
        if (cudaMalloc(&ent.ring_dev, rbytes) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        size_t off = 0;
        for (const auto& rg : rs.regions) {
            if (rg.bytes == 0) continue;
            if (cudaMemcpyAsync(static_cast<uint8_t*>(ent.ring_dev) + off, rg.dev, rg.bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                cudaGetLastError();
                return;
            }
            off += rg.bytes;
        }
        ent.ring_bytes = rbytes;
    }
    // Pre-derive chunk-major FP16 K + pre-transposed key-permuted FP8 Vt for Hybrid Cascade TC Attention (once per root!).
    uint64_t cascade_bytes = 0;
    const int64_t ckeys = n_tokens & ~(int64_t) 31;
    if (m_.kv_type() == KvType::F8 && ckeys >= 256) {
        bool c_ok = true;
        for (int l = 0; l < g_.n_layers && c_ok; ++l) {
            if (g_.swa[(size_t) l]) continue;
            const LayerShape s = g_.shape(l);
            if (!s.one || s.hd != 512) continue;
            Gemma4Model::FullLayerCascade fc;
            fc.layer = l;
            fc.n_keys = ckeys;
            const size_t kb = cascade_k_bytes(ckeys, s.n_kv);
            const size_t vb = (size_t) ckeys * (size_t) s.n_kv * 512 * sizeof(uint8_t);
            if (cudaMalloc(&fc.k_i8, kb) != cudaSuccess || cudaMalloc(&fc.v_t_fp8, vb) != cudaSuccess) {
                cudaGetLastError();
                if (fc.k_i8) cudaFree(fc.k_i8);
                if (fc.v_t_fp8) cudaFree(fc.v_t_fp8);
                c_ok = false;
                break;
            }
            fc.bytes = kb + vb;
            try {
                derive_prefix_kv_cascade(caches_[(size_t) l], m_.layer(l).k_norm, m_.layer(l).rope, s, m_.kv_type(), ckeys,
                                         fc.k_i8, fc.v_t_fp8, stream_);
            } catch (const std::exception&) {
                cudaFree(fc.k_i8);
                cudaFree(fc.v_t_fp8);
                c_ok = false;
                break;
            }
            cascade_bytes += fc.bytes;
            ent.cascade_kv.push_back(fc);
        }
        if (!c_ok) {
            for (auto& fc : ent.cascade_kv) {
                if (fc.k_i8) cudaFree(fc.k_i8);
                if (fc.v_t_fp8) cudaFree(fc.v_t_fp8);
            }
            ent.cascade_kv.clear();
            cascade_bytes = 0;
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return;
    ent.ids.assign(tokens, tokens + n_tokens);
    ent.prefix_id = m_.next_prefix_id();
    ent.vram_bytes = ent.pinned_bytes + ent.tail_bytes + ent.ring_bytes + cascade_bytes;
    const std::lock_guard<std::mutex> lk(m_.vram_prefix_mu());
    auto& list = m_.vram_prefixes();
    while (!list.empty() && (list.size() >= Gemma4Model::kVramPrefixMaxEntries ||
                             m_.vram_prefix_bytes() + ent.vram_bytes > Gemma4Model::kVramPrefixMaxBytes)) {
        auto victim = std::min_element(list.begin(), list.end(),
                                       [](const auto& a, const auto& b) { return a.last_used < b.last_used; });
        m_.vram_prefix_bytes() = m_.vram_prefix_bytes() > victim->vram_bytes ? m_.vram_prefix_bytes() - victim->vram_bytes : 0;
        list.erase(victim);
    }
    ent.last_used = ++m_.vram_prefix_clock();
    const uint64_t pid = ent.prefix_id;
    const uint64_t vb = ent.vram_bytes;
    const uint64_t pb = ent.pinned_bytes;
    m_.vram_prefix_bytes() += vb;
    list.push_back(std::move(ent));
    shared_prefix_id_ = pid;
    shared_prefix_len_ = n_tokens;
    basalt::log::info("basalt gemma4", "vmm-cache: pinned VRAM root prefix #%llu (%lld tokens, %.1f MiB zero-copy VMM + %.1f MiB tail/ring; %zu roots, %.1f MiB total)",
                      (unsigned long long) pid, (long long) n_tokens, (double) pb / 1048576.0,
                      (double) (vb - pb) / 1048576.0, list.size(), (double) m_.vram_prefix_bytes() / 1048576.0);
}

model::Result Session::vram_prefix_restore(const int32_t* tokens, int64_t prefix_tokens) {
    if (!vram_prefix_enabled() || !tokens || prefix_tokens < 1024)
        return {model::Status::Error, "gemma4: VRAM prefix restore unavailable"};
    std::vector<core::ElasticArray::PinnedExtent> pinned_copy;
    uint64_t pinned_bytes = 0;
    const void* tail_dev = nullptr;
    size_t tail_bytes = 0;
    const void* ring_dev = nullptr;
    size_t ring_bytes = 0;
    uint64_t pid = 0;
    {
        const std::lock_guard<std::mutex> lk(m_.vram_prefix_mu());
        for (auto& ent : m_.vram_prefixes()) {
            if (ent.positions == prefix_tokens && std::memcmp(ent.ids.data(), tokens, (size_t) prefix_tokens * sizeof(int32_t)) == 0) {
                ent.last_used = ++m_.vram_prefix_clock();
                pinned_copy = ent.pinned_full;
                pinned_bytes = ent.pinned_bytes;
                tail_dev = ent.tail_dev;
                tail_bytes = ent.tail_bytes;
                ring_dev = ent.ring_dev;
                ring_bytes = ent.ring_bytes;
                pid = ent.prefix_id;
                break;
            }
        }
    }
    if (pinned_copy.empty()) return {model::Status::Error, "gemma4: VRAM root prefix no longer cached"};
    cudaStreamSynchronize(stream_);
    std::string err;
    const uint64_t attached = pooled_.attach_pinned_full(pinned_copy, m_.kv_pool(), err);
    if (attached != pinned_bytes)
        return {model::Status::Error, "gemma4: attach_pinned_full failed: " + err};
    if (model::Result b = kv_back(prefix_tokens); !b.ok()) return b;
    if (tail_bytes > 0 && tail_dev) {
        if (cudaMemcpyAsync(pooled_.full_base() + pinned_bytes, tail_dev, tail_bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "gemma4: VRAM root tail D2D restore failed"};
    }
    if (ring_bytes > 0 && ring_dev) {
        core::RunningState rs;
        if (model::Result r = running_state(prefix_tokens, false, rs); !r.ok()) return r;
        size_t off = 0;
        for (const auto& rg : rs.regions) {
            if (rg.bytes == 0) continue;
            if (off + rg.bytes > ring_bytes) return {model::Status::Error, "gemma4: VRAM root ring size mismatch"};
            if (cudaMemcpyAsync(rg.dev, static_cast<const uint8_t*>(ring_dev) + off, rg.bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return {model::Status::Error, "gemma4: VRAM root ring D2D restore failed"};
            off += rg.bytes;
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "gemma4: VRAM root restore sync failed"};
    hist_.assign(tokens, tokens + prefix_tokens);
    shared_prefix_id_ = pid;
    shared_prefix_len_ = prefix_tokens;
    win_rows_ = 0;
    head_rows_ = 0;
    batch_logits_ = nullptr;
    stale_ = false;
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    if (pooled_.empty()) return {};
    bool refused = false;
    std::string err;
    if (pooled_.back(std::min<int64_t>(positions, m_.context()), m_.kv_pool(), m_.clear_stream(), refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "gemma4: " + err};
}

// Give back pages past `positions`; keep captured CUDA graphs alive across idle slot handoffs.
void Session::kv_trim(int64_t positions) {
    if (pooled_.empty()) return;
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        shared_prefix_id_ = 0;
        shared_prefix_len_ = 0;
        batch_logits_ = nullptr;
    } else if (positions < shared_prefix_len_) {
        shared_prefix_len_ = positions;
    }
    pooled_.trim(positions, m_.kv_pool());
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty()) return {};
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) m_.kv_pool().pool.free() / 1048576.0, (double) m_.kv_pool().pool.budget() / 1048576.0,
                  (long long) pooled_.backed(), (double) pooled_.backing() / 1048576.0);
    return line;
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    if (!pooled_.empty()) return {{m_.device(), pooled_.backing()}};
    uint64_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l) n += g_.swa[(size_t) l] ? 2 * ring_bytes(l) : cells_bytes_layer(l);
    return {{m_.device(), n}};
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

// the tier's lookups when experts are off the card; else every lookup is a hit
Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    return core::tier_cards({&t, 1});
}

}  // namespace basalt::models::gemma4
