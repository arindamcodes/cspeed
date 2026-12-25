// src/models/inkling2/session_state.cpp - a session's cache state: positions, trims, copies, saved cells, KV room and the experts' counts.
#include "models/inkling2/session_internal.hpp"

namespace basalt::models::inkling2 {

// False once a cache's backing could not be confirmed (a clear or a release): the model stops then.
bool Session::caches_usable() {
    bool ok = dspark_.usable();   // DSPARK HOOK
    for (const core::PooledKv& p : pooled_) ok = ok && p.usable();
    if (!ok && !m_.wedged()) {
        m_.wedge();
        basalt::log::error("basalt inkling2", "a cache's device memory could not be confirmed: every later request is refused");
    }
    return ok;
}

// The positions every full-attention cache backs: the visits' and the drafter's full layers'.
void Session::count_backed() {
    backed_ = m_.context();
    for (const core::PooledKv& p : pooled_)   // the positions the mapped granules hold
        if (!p.empty() && p.position_bytes() > 0) backed_ = std::min(backed_, (int64_t) (p.cell_backing() / p.position_bytes()));
    if (m_.paged_kv()) {
        if (!holding_ && host_bt_.empty()) backed_ = 0;
        else backed_ = std::min(backed_, (int64_t) host_bt_.size() * (int64_t) kKvBlockSize);
    }
    if (dspark_.on()) backed_ = std::min(backed_, std::max<int64_t>(0, dspark_.backed_cells() - kDsBlock));
}

bool Session::upload_block_table(std::string& err) {
    if (!m_.paged_kv() || host_bt_.empty()) return true;
    if ((int32_t) host_bt_.size() > block_table_cap_) {
        err = "inkling2 paged-kv: block table exceeds context capacity";
        return false;
    }
    size_t first_diff = 0;
    const size_t common = std::min(host_bt_.size(), uploaded_bt_.size());
    while (first_diff < common && host_bt_[first_diff] == uploaded_bt_[first_diff]) ++first_diff;
    if (first_diff == host_bt_.size() && host_bt_.size() == uploaded_bt_.size()) return true;
    if (first_diff < host_bt_.size()) {
        const size_t n_upload = host_bt_.size() - first_diff;
        std::memcpy(block_table_h_ + first_diff, host_bt_.data() + first_diff, n_upload * sizeof(int32_t));
        const core::OnDevice on(m_.device());
        if (cudaMemcpyAsync(block_table_d_ + first_diff, block_table_h_ + first_diff, n_upload * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "inkling2 paged-kv: block table upload failed";
            return false;
        }
        stream_dirty_ = true;
    }
    if (first_diff < uploaded_bt_.size() || (uploaded_bt_.size() < 8 && host_bt_.size() >= 8)) ++bt_prefix_gen_;
    uploaded_bt_ = host_bt_;
    return true;
}

bool Session::apply_cow_ops(const std::vector<core::CopyOnWriteOp>& ops, std::string& err) {
    if (ops.empty()) return true;
    const core::OnDevice on(m_.device());
    const int n_full = m_.paged_full_visits();
    const int rb = m_.paged_row_bytes();
    for (const core::CopyOnWriteOp& op : ops) {
        for (int fi = 0; fi < n_full; ++fi)
            copy_kv_block_pair(m_.paged_k(fi), m_.paged_v(fi), op.src_block, op.dst_block, rb, stream_);
    }
    if (cudaGetLastError() != cudaSuccess) {
        err = "inkling2 paged-kv: copy-on-write block copy failed";
        return false;
    }
    stream_dirty_ = true;
    return true;
}

// The decode read-ahead's saved expert addresses (rec_blobs_, written by the window before) are dropped once a copy has
// moved or gone since: their memory may hold another expert or be unmapped. The epoch counts as seen once the drop is
// queued.
bool Session::drop_stale_read_ahead(std::string& err) {
    const uint64_t epoch = m_.placement_epoch();
    if (seen_epoch_ == epoch) return true;
    if (cudaMemsetAsync(rec_n_, 0, (size_t) g_.visits.size() * 4, stream_) != cudaSuccess) {
        err = "inkling2: the read-ahead records could not be dropped";
        return false;
    }
    seen_epoch_ = epoch;
    return true;
}

// The KV pool: before a run reaches `positions`, the full visits' caches and the drafter's full layers back them from
// their card's pool (in steps of an allocation granule of the visits' caches), and when the card has no room the RAM
// experts' card copies go back to RAM first, the lowest ranked first, until the grow leaves the effective reserve
// (held_free) free by the counted room, as far as copies remain: best effort. False when the pool is short (nothing
// changes then), or when even without any copy the card has no room.
bool Session::ensure_positions(int64_t positions, std::string& err, int64_t write_from) {
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    if (m_.paged_kv()) {
        const int64_t wf = write_from >= 0 ? write_from : (int64_t) hist_.size();
        std::vector<core::CopyOnWriteOp> cow_ops;
        std::vector<int32_t> new_bt;
        if (!m_.paged_mgr()->allocate_slots(seq_id_, positions, wf, cow_ops, new_bt)) {
            err = "the paged KV block pool has no room for " + std::to_string(positions) + " positions (" +
                  m_.paged_mgr()->summary_line() + ")";
            return false;
        }
        if (!apply_cow_ops(cow_ops, err)) return false;
        if (new_bt != host_bt_) {
            host_bt_ = std::move(new_bt);
            if (!upload_block_table(err)) return false;
        }
        if (holding_ && positions <= backed_ && (!dspark_.on() || dspark_.backed_cells() >= positions + kDsBlock)) {
            count_backed();
            return true;
        }
    } else if (positions <= backed_) {
        return true;
    }
    const int64_t target = std::min<int64_t>(m_.context(), (positions + kv_step() - 1) / kv_step() * kv_step());
    // without --vram-reserve-mib a slot that takes a conversation beside another one counts its window graphs at their
    // cap (InklingModel::slots_holding): the keep counts one slot's
    const bool takes = !holding_;
    const uint64_t graph_room = takes && !m_.spare_given() && m_.slots_holding() > 0
                                    ? (uint64_t) kWindowGraphs * kWindowGraphMiB * kPlanMiB : 0;
    uint64_t grow = grow_bytes(target, positions) + graph_room;
    const uint64_t keep_free = m_.held_free(m_.elastic_keep());
    const int64_t at = backed_;
    // the pool first: a short pool changes nothing
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t need = grow_on(c, target, positions); need > m_.kv_pool(c).pool.free()) {
            err = "the KV pool has no room for " + std::to_string(target) + " positions in this slot (" +
                  std::to_string(m_.kv_pool(c).pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    // the copies go back until the grow leaves the reserve free by the counted room (the caches take the reserve itself
    // only once no copy is left: the reserve is the copies' target, not a floor the caches stop at)
    const int64_t before = m_.card_copies();
    const auto make_room = [&] {   // false: a demote failed (the model is wedged then)
        if (give_back(grow + keep_free, [&] { return m_.room(); }, [&] { return m_.promoted(); },
                      [&](uint64_t b, uint64_t& freed) { return feed_heat() && m_.demote(b, freed); }))
            return true;
        err = "the caches cannot grow: the expert copies could not go back to RAM";
        return false;
    };
    const auto log_grow = [&](bool ok) {
        if (m_.card_copies() != before || m_.wedged())
            m_.log_copy_change(((ok ? "cache grow to " : "cache grow failed for ") + std::to_string(target) + " positions at " +
                                std::to_string(at)).c_str(), before, grow);
    };
    if (!make_room()) {
        log_grow(false);
        return false;
    }
    uint64_t backing0 = backing_bytes();
    bool out_of_memory = false;   // the failure was the device lacking the memory, nothing left half done
    const auto map = [&] {
        for (int c = 0; c < m_.cards(); ++c) {
            if (pooled_[c].empty()) continue;
            const core::OnDevice on(m_.card_device(c));
            bool refused = false;
            if (!pooled_[c].back(target, m_.kv_pool(c), nullptr, refused, err)) {
                out_of_memory = pooled_[c].out_of_memory();
                return false;
            }
        }
        // DSPARK HOOK: the drafter's full layers, counted in the main card's pool
        core::SharedKvPool& p0 = m_.kv_pool(0);
        const uint64_t want = dspark_.grow_bytes(target, positions), d0 = dspark_.backing_bytes();
        {
            const std::lock_guard<std::mutex> lk(p0.mu);
            if (!p0.pool.take(want)) {
                err = "the KV pool has no room for the drafter's cells";
                return false;
            }
        }
        const bool ok = dspark_.ensure(target, positions, err);
        if (const uint64_t got = dspark_.backing_bytes() - d0; got < want) {
            const std::lock_guard<std::mutex> lk(p0.mu);
            p0.pool.give(want - got);
        }
        if (ok) return true;
        out_of_memory = dspark_.out_of_memory();
        return false;
    };
    bool mapped = map();
    if (mapped) m_.grow_mapped();
    if (!mapped && out_of_memory && caches_usable()) {
        // The card has less free memory than placement counted (another program, or graphs and modules past the spare
        // took it). As without the count: read the card again, send copies back for the grow and try once more. From
        // here placement depends on that reading, which the line says once for each episode of refusals.
        if (m_.grow_short())
            basalt::log::warn("basalt inkling2", "elastic spill: placement changed by a memory shortage at position %lld (%s)",
                              (long long) at, err.c_str());
        m_.sync_room();
        backing0 = backing_bytes();   // the reading includes what the first try mapped
        grow = grow_bytes(target, positions) + graph_room;    // and the retry needs only what it left
        if (make_room()) {
            err.clear();
            mapped = map();
        }
    }
    m_.account((int64_t) backing_bytes() - (int64_t) backing0);
    log_grow(mapped);
    count_backed();
    if (!mapped) {   // no room even with every copy back: this request is refused, as when the context does not fit
        caches_usable();
        err = "the caches cannot grow to " + std::to_string(target) + " positions: " + err;
        return false;
    }
    if (positions > backed_) {
        err = "the caches do not back the requested positions";
        return false;
    }
    if (takes) {
        holding_ = true;
        graph_room_ = graph_room;
        ++m_.slots_holding();
        m_.account((int64_t) graph_room);
    }
    return true;
}

// The caches give their pools back what lies past `keep` positions.
bool Session::trim_to(int64_t keep) {
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    if (m_.paged_kv()) {
        if (keep <= 0) {
            m_.paged_mgr()->release_sequence(seq_id_);
            host_bt_.clear();
            uploaded_bt_.clear();
            ++bt_prefix_gen_;
        } else {
            std::vector<int32_t> new_bt;
            m_.paged_mgr()->trim_sequence(seq_id_, keep, new_bt);
            if (new_bt != host_bt_) {
                host_bt_ = std::move(new_bt);
                std::string dummy;
                (void) upload_block_table(dummy);
            }
        }
    }
    const uint64_t base = backing_bytes(), d0 = dspark_.backing_bytes();
    const int64_t backed_keep = keep <= 0 ? 0 : std::max(keep, kv_floor());   // 0: the conversation left, the rings too
    for (int c = 0; c < m_.cards(); ++c)
        if (!pooled_[c].empty()) {
            const core::OnDevice on(m_.card_device(c));
            pooled_[c].trim(backed_keep, m_.kv_pool(c));
        }
    dspark_.trim(keep);
    if (const uint64_t d1 = dspark_.backing_bytes(); d1 < d0) {   // DSPARK HOOK
        const std::lock_guard<std::mutex> lk(m_.kv_pool(0).mu);
        m_.kv_pool(0).pool.give(d0 - d1);
    }
    m_.account((int64_t) backing_bytes() - (int64_t) base);
    if (backed_keep == 0 && holding_) {   // the conversation left: its window graphs with it, and their count
        cudaStreamSynchronize(stream_);
        graphs_.clear();
        m_.account(-(int64_t) graph_room_);
        graph_room_ = 0;
        holding_ = false;
        --m_.slots_holding();
    }
    count_backed();
    if ((int64_t) hist_.size() > keep) hist_.resize((size_t) keep);
    return caches_usable();
}

// ---- the copies' ranking: the lookups of the rows the windows keep (decode_kept), and of prompt rows read through the
// decode path, a per-visit kernel each (heat_fold), summed over the sessions at each placement change.
void Session::fold_rows(int rows, cudaStream_t st, int row0) {
    win_rows_ = 0;
    if (rows <= 0) return;
    heat_fold(win_ids_ + (size_t) row0 * g_.n_used, visit_layer_, (int) g_.visits.size(), sh_->max_rows, rows, g_.n_used,
              g_.n_expert, heat_tally_, st ? st : stream_);
    heat_rows_ += rows;
}

bool Session::feed_heat() {
    if (m_.wedged()) return false;
    if (!heat_tally_) return true;
    const auto& owners = sh_->heat_sessions;
    for (Session* o : owners)
        if (!o->settle_hits()) return false;
    std::vector<std::vector<uint32_t>> samples(owners.size());
    for (size_t i = 0; i < owners.size(); ++i) {
        Session& o = *owners[i];
        samples[i].resize((size_t) expert_pairs());
        if (core::window_sync::host_sync(o.stream_) != cudaSuccess ||
            basalt::core::device_copy(samples[i].data(), o.heat_tally_, samples[i].size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            m_.wedge();   // no ranking from a partial sample
            basalt::log::error("basalt inkling2", "expert lookup counters could not be read; restart the engine");
            return false;
        }
    }
    std::vector<uint32_t> delta((size_t) expert_pairs(), 0u);
    int64_t rows = 0;
    for (size_t i = 0; i < owners.size(); ++i) {
        Session& o = *owners[i];
        o.heat_last_.resize(delta.size(), 0u);
        for (size_t pair = 0; pair < delta.size(); ++pair) delta[pair] += samples[i][pair] - o.heat_last_[pair];   // wraps
        o.heat_last_ = std::move(samples[i]);
        rows += o.heat_rows_;
        o.heat_rows_ = 0;
    }
    if (rows > 0) m_.learn(delta, rows);
    return true;
}

int64_t Session::next_rebalance_after(int64_t pos) const {
    int64_t at = next_rebalance_;
    if (at <= pos) at += ((pos - at) / kRebalanceRows + 1) * kRebalanceRows;
    return at;
}

// Swaps copies for hotter RAM experts at position `at`: a request's start (the next one kRebalanceRows later), or a decode
// window at a scheduled position.
void Session::rebalance_copies(int64_t at, bool request) {
    if (m_.wedged()) return;
    next_rebalance_ = request ? at + kRebalanceRows : next_rebalance_after(at);
    if (!rebalances() || !feed_heat()) return;
    const int64_t before = m_.card_copies();
    const int n = m_.rebalance(kRebalanceSwaps);   // paid copies only; the loan stays
    if (n > 0 || m_.wedged()) m_.log_copy_change(("rebalance at " + std::to_string(at) + " (" + std::to_string(n) + " swaps)").c_str(), before, 0, true);
}

// `at`: the prompt's position (-1: a sleep)
bool Session::recall_loan(int64_t at) {
    if (m_.wedged()) return false;
    if (m_.loaned() > 0 && !settle_hits()) return false;
    return m_.recall_loan(stream_, at < 0 ? std::string("prompt loan recall at sleep") : "prompt loan recall at " + std::to_string(at));
}

Served Session::served(int l, int e) const {
    if (m_.on_card(l, e)) return Served::Card;
    if (m_.on_loan(l, e)) return Served::Loan;
    return m_.peer_held(l, e) ? Served::Peer : Served::Ram;
}

// Banks the lookups so far where their experts were: runs before every placement change, so a lookup counts where it
// was served, not where its expert is later.
bool Session::settle_hits() {
    if (!m_.has_spill() || !ex_tally_) return true;
    tally_dirty_ = true;
    if (!refresh_tally()) {
        m_.wedge();
        basalt::log::error("basalt inkling2", "expert lookup counters could not be read; restart the engine");
        return false;
    }
    hits_.settle(tally_h_, g_.n_expert, [&](int l, int e) { return served(l, e); });
    return true;
}

// A conversation starts over (a prompt at position 0, `at`), or resumes at `at` needing at most half the positions its
// caches back (resume_trims): the caches give back the cells past what the prompt needs (never below the base), and the
// RAM experts come back to the card while it has room. Any other resume leaves both as they are.
bool Session::restart_positions(int64_t positions, int64_t at) {
    if (m_.paged_kv() && at == 0) {
        m_.paged_mgr()->release_sequence(seq_id_);
        host_bt_.clear();
        uploaded_bt_.clear();
        ++bt_prefix_gen_;
        hist_.clear();
        backed_ = 0;
    }
    const int64_t keep = kept_positions(positions, kv_step(), kv_step(), m_.context());
    if (at > 0 && !resume_trims(keep, backed_)) return true;
    if (!feed_heat()) return false;
    if (keep < backed_ && !trim_to(keep)) return false;
    if (m_.promoted() < m_.spill().spilled && !m_.lent()) {
        const int64_t before = m_.card_copies();
        const uint64_t grow = grow_bytes(keep, keep);
        m_.promote(m_.held_free(m_.elastic_keep()) + grow);
        m_.note_shortage("position " + std::to_string(at));
        m_.log_copy_change(at == 0 ? "new conversation" : ("resume at " + std::to_string(at)).c_str(), before, grow);
    }
    return !m_.wedged();
}

size_t Session::running_bytes() const {
    size_t n = 0;
    for (const VisitCache& c : vc_) n += (c.ring ? 2 * kv_bytes_of(c) : 0) + conv_ring_bytes();
    return n + dspark_.running_bytes();   // DSPARK HOOK
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kWindowRows)
        return {model::Status::Error, "inkling2: the rings have moved on more than " + std::to_string(kWindowRows) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "inkling2: a checkpoint past the session's position"};
    st.head.clear();
    st.regions.clear();
    st.peer_regions.clear();
    const size_t kv_ring = (size_t) kConvRing * kKvHeads * kHeadDim * 4, e_ring = (size_t) kConvRing * g_.n_embd * 4;
    for (size_t i = 0; i < vc_.size(); ++i) {   // the second card's visits go with its stream
        const VisitCache& c = vc_[i];
        std::vector<core::DeviceRegion>& to = slot_card_[i] ? st.peer_regions : st.regions;
        if (c.ring) {   // the cells the positions up to pos + kWindowRows sit in: the ring's first ones until it wraps
            const size_t cells = (size_t) std::min<int64_t>(c.cap, pos + kWindowRows);
            const size_t rb = visit_row_bytes(true);
            to.push_back({c.k, (size_t) kKvHeads * cells * rb});
            to.push_back({c.v, (size_t) kKvHeads * cells * rb});
        }
        to.push_back({c.k_ring, kv_ring});
        to.push_back({c.v_ring, kv_ring});
        to.push_back({c.a_ring, e_ring});
        to.push_back({c.m_ring, e_ring});
    }
    dspark_.running_state(pos, save, st);   // DSPARK HOOK
    st.stream = stream_;
    if (lane_[1].stream) {
        st.peer_stream = lane_[1].stream;
        st.peer_device = lane_[1].device;
    }
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (!dspark_.running_restored(pos, head))
        return {model::Status::Error, "inkling2: restoring the drafter's state failed"};
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    stale_ = false;   // the rings are the checkpoint's again
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (const VisitCache& c : vc_)
        if (!c.ring) n += 2 * (size_t) positions * cell_bytes();
    return n + dspark_.cells_bytes(positions);   // DSPARK HOOK
}

// A full-attention visit's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (m_.wedged()) return wedged();
    if (positions < 0 || positions > backed_) return {model::Status::Error, "inkling2: positions past the backed caches"};
    const core::OnDevice on_main(m_.device());
    cudaStreamSynchronize(stream_);
    if (lane_[1].stream) cudaStreamSynchronize(lane_[1].stream);   // the second card's caches stand on its stream
    kv.clear();
    const size_t run = (size_t) positions * cell_bytes();
    for (const VisitCache& c : vc_) {
        if (c.ring) continue;
        const core::OnDevice here(m_.card_device(slot_card_[(size_t) (&c - vc_.data())]));   // the visit's caches stand on its own card
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = kKvHeads;
        k.head_dim = kHeadDim;
        k.k.resize_for_overwrite(run);
        k.v.resize_for_overwrite(run);
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            if (!m_.paged_kv()) {
                return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                    return basalt::core::device_copy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
                });
            }
            const size_t cb = (size_t) cell_bytes();
            const size_t blk_b = (size_t) kKvBlockSize * cb;
            size_t off = 0;
            for (int64_t pos = 0; pos < positions; pos += kKvBlockSize) {
                const int32_t lb = (int32_t) (pos >> kKvBlockShift);
                const int32_t pb = host_bt_[(size_t) lb];
                const size_t chunk = (size_t) std::min<int64_t>(kKvBlockSize, positions - pos) * cb;
                const bool ok = to.visit(off, chunk, [&](uint8_t* p, size_t n, size_t seg_at) {
                    return basalt::core::device_copy(p, (const uint8_t*) dev + (size_t) pb * blk_b + (seg_at - off), n,
                                                     cudaMemcpyDeviceToHost) == cudaSuccess;
                });
                if (!ok) return false;
                off += chunk;
            }
            return true;
        };
        if (!down(c.k, k.k) || !down(c.v, k.v)) return {model::Status::Error, "inkling2: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    if (!dspark_.save_cells(kv, positions, stream_)) return {model::Status::Error, "inkling2: reading the drafter's cache back failed"};   // DSPARK HOOK
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (m_.wedged()) return wedged();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "inkling2: positions past the context"};
    if (std::string e; !ensure_positions(positions, e, 0)) return grow_failed(e);
    const core::OnDevice on_main(m_.device());
    cudaStreamSynchronize(stream_);
    if (lane_[1].stream) cudaStreamSynchronize(lane_[1].stream);   // the second card's caches stand on its stream
    const size_t run = (size_t) positions * cell_bytes();
    size_t i = 0;
    for (const VisitCache& c : vc_) {
        if (c.ring) continue;
        const core::OnDevice here(m_.card_device(slot_card_[(size_t) (&c - vc_.data())]));   // the visit's caches stand on its own card
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != kKvHeads ||
            kv[i].k.size() < run || kv[i].v.size() < run)
            return {model::Status::Error, "inkling2: a parked conversation has other caches"};
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            if (!m_.paged_kv()) {
                return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                    return basalt::core::device_copy((uint8_t*) dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
                });
            }
            const size_t cb = (size_t) cell_bytes();
            const size_t blk_b = (size_t) kKvBlockSize * cb;
            size_t off = 0;
            for (int64_t pos = 0; pos < positions; pos += kKvBlockSize) {
                const int32_t lb = (int32_t) (pos >> kKvBlockShift);
                const int32_t pb = host_bt_[(size_t) lb];
                const size_t chunk = (size_t) std::min<int64_t>(kKvBlockSize, positions - pos) * cb;
                const bool ok = from.visit(off, chunk, [&](const uint8_t* p, size_t n, size_t seg_at) {
                    return basalt::core::device_copy((uint8_t*) dev + (size_t) pb * blk_b + (seg_at - off), p, n,
                                                     cudaMemcpyHostToDevice) == cudaSuccess;
                });
                if (!ok) return false;
                off += chunk;
            }
            return true;
        };
        if (!up(c.k, kv[i].k) || !up(c.v, kv[i].v)) return {model::Status::Error, "inkling2: writing a cache back failed"};
        ++i;
    }
    if (dspark_.on() && !dspark_.restore_cells(kv, i, positions, stream_))   // DSPARK HOOK
        return {model::Status::Error, "inkling2: a parked conversation has no drafter cells"};
    if (i != kv.size()) return {model::Status::Error, "inkling2: a parked conversation has other caches"};
    return {};
}

// ---- the KV pool (model/adapter.hpp)
model::Result Session::kv_back(int64_t positions) {
    if (m_.wedged()) return wedged();
    if (positions > m_.context()) return {model::Status::Refused, "inkling2: positions past the context"};
    if (std::string e; !ensure_positions(positions, e)) return grow_failed(e);
    return {};
}

std::string Session::kv_pool_line() const {
    if (m_.paged_kv() && m_.paged_mgr()) {
        const uint64_t gh = sh_ ? sh_->batch.graph_hits : 0, gm = sh_ ? sh_->batch.graph_misses : 0, gc = sh_ ? sh_->batch.graph_captures : 0;
        const uint64_t gt = gh + gm;
        char gbuf[128];
        std::snprintf(gbuf, sizeof gbuf, "; graphs=%llu/%llu (%.1f%% replay, cap=%llu)",
                      (unsigned long long) gh, (unsigned long long) gt,
                      gt ? 100.0 * (double) gh / (double) gt : 0.0, (unsigned long long) gc);
        return m_.paged_mgr()->summary_line() + "; slot backs " + std::to_string(backed_) + " positions" + gbuf;
    }
    char line[200];
    const core::KvPool& p = m_.kv_pool(0).pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) p.free() / 1048576.0, (double) p.budget() / 1048576.0, (long long) backed_,
                  (double) backing_bytes() / 1048576.0);
    return line;
}

namespace {
constexpr uint32_t kPagedSnapMagic = 0x494E4B32u;   // 'INK2'
struct PagedSnapHeader {
    uint32_t magic = kPagedSnapMagic;
    int64_t pos = 0;
    uint32_t head_bytes = 0;
    uint32_t n_regions = 0;
    uint32_t n_dspark_kv = 0;
};
struct PagedSnapKvHeader {
    int32_t format = 0;
    int32_t page_size = 1;
    int32_t heads = 0;
    int32_t head_dim = 0;
    int64_t cells = 0;
    uint64_t k_bytes = 0;
    uint64_t v_bytes = 0;
    uint64_t k_scale_bytes = 0;
    uint64_t v_scale_bytes = 0;
};
}  // namespace

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    if (!m_.paged_kv() || positions <= 0) return false;
    const auto* src = dynamic_cast<const Session*>(&from);
    return src != nullptr && &src->m_ == &m_ && src != this && !src->stale_ && positions <= src->backed_;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!m_.paged_kv()) return {model::Status::NotImplemented, "not paged"};
    if (m_.wedged()) return wedged();
    auto* src = dynamic_cast<Session*>(&from);
    if (!src || &src->m_ != &m_ || src == this) return {model::Status::Error, "inkling2 paged-kv: invalid CoW source session"};
    const core::OnDevice on(m_.device());
    cudaStreamSynchronize(src->stream_);
    cudaStreamSynchronize(stream_);
    std::vector<int32_t> new_bt;
    if (!m_.paged_mgr()->cow_fork_sequence(src->seq_id_, seq_id_, positions, new_bt))
        return {model::Status::Error, "inkling2 paged-kv: CoW fork failed"};
    host_bt_ = std::move(new_bt);
    std::string err;
    if (!upload_block_table(err)) return {model::Status::Error, err};
    if (positions <= (int64_t) src->hist_.size()) hist_.assign(src->hist_.begin(), src->hist_.begin() + positions);
    if (!ensure_positions(positions, err, positions)) return grow_failed(err);
    if (dspark_.on()) {
        std::vector<core::ConversationKv> dkv;
        if (!src->dspark_.save_cells(dkv, positions, src->stream_))
            return {model::Status::Error, "inkling2 paged-kv: reading source drafter cells failed"};
        size_t idx = 0;
        if (!dspark_.restore_cells(dkv, idx, positions, stream_))
            return {model::Status::Error, "inkling2 paged-kv: restoring drafter cells failed"};
    }
    stale_ = false;
    return {};
}

int64_t Session::paged_prefix_match(const int32_t* tokens, int64_t n_tokens) {
    if (!m_.paged_kv() || !m_.paged_mgr() || !tokens || n_tokens < kKvBlockSize) return 0;
    const core::PrefixMatch m = m_.paged_mgr()->match_prefix(tokens, n_tokens, /*require_snapshot=*/true);
    return m.resumable_tokens;
}

model::Result Session::paged_prefix_restore(const int32_t* tokens, int64_t prefix_tokens) {
    if (!m_.paged_kv() || !m_.paged_mgr()) return {model::Status::NotImplemented, "not paged"};
    if (m_.wedged()) return wedged();
    if (prefix_tokens <= 0 || (prefix_tokens % kKvBlockSize) != 0)
        return {model::Status::Error, "inkling2 paged-kv: unaligned prefix restore"};
    const core::PrefixMatch m = m_.paged_mgr()->match_prefix(tokens, prefix_tokens, /*require_snapshot=*/true);
    if (m.resumable_tokens != prefix_tokens || !m.snapshot.payload || m.snapshot.payload->size() < sizeof(PagedSnapHeader))
        return {model::Status::Refused, "inkling2 paged-kv: radix prefix evicted before restore"};
    const auto& buf = *m.snapshot.payload;
    PagedSnapHeader hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    if (hdr.magic != kPagedSnapMagic || hdr.pos != prefix_tokens)
        return {model::Status::Error, "inkling2 paged-kv: corrupt boundary snapshot"};

    // Zero-copy attach physical KV blocks from the Radix Trie.
    std::vector<int32_t> new_bt;
    if (!m_.paged_mgr()->attach_prefix(seq_id_, tokens, prefix_tokens, new_bt))
        return {model::Status::Refused, "inkling2 paged-kv: attach_prefix failed"};
    host_bt_ = std::move(new_bt);
    std::string err;
    if (!upload_block_table(err)) return {model::Status::Error, err};
    hist_.assign(tokens, tokens + prefix_tokens);
    // Map sliding-window rings + DSpark full layer with zero new full-KV blocks and zero CoW.
    if (!ensure_positions(prefix_tokens, err, prefix_tokens)) return grow_failed(err);

    const core::OnDevice on(m_.device());
    core::RunningState rs;
    if (model::Result rr = running_state(prefix_tokens, /*save=*/false, rs); !rr.ok()) return rr;
    if (rs.regions.size() != hdr.n_regions)
        return {model::Status::Error, "inkling2 paged-kv: snapshot region count mismatch"};

    size_t off = sizeof(PagedSnapHeader);
    if (off + hdr.head_bytes > buf.size()) return {model::Status::Error, "inkling2 paged-kv: truncated snapshot head"};
    const uint8_t* head_ptr = hdr.head_bytes > 0 ? buf.data() + off : nullptr;
    off += hdr.head_bytes;
    size_t total_reg_bytes = 0;
    std::vector<size_t> reg_src_off(hdr.n_regions, 0);
    for (uint32_t i = 0; i < hdr.n_regions; ++i) {
        uint64_t rbytes = 0;
        if (off + sizeof(rbytes) > buf.size()) return {model::Status::Error, "inkling2 paged-kv: truncated region header"};
        std::memcpy(&rbytes, buf.data() + off, sizeof(rbytes));
        off += sizeof(rbytes);
        if (rbytes != rs.regions[i].bytes || off + rbytes > buf.size())
            return {model::Status::Error, "inkling2 paged-kv: snapshot region size mismatch"};
        reg_src_off[i] = off;
        total_reg_bytes += (size_t) rbytes;
        off += (size_t) rbytes;
    }
    {
        const std::lock_guard<std::mutex> stage_lk(sh_->snap_stage_mu);
        uint8_t* stage = sh_->ensure_snap_stage(total_reg_bytes);
        if (stage) {
            size_t soff = 0;
            for (uint32_t i = 0; i < hdr.n_regions; ++i) {
                const size_t rb = rs.regions[i].bytes;
                std::memcpy(stage + soff, buf.data() + reg_src_off[i], rb);
                if (cudaMemcpyAsync(rs.regions[i].dev, stage + soff, rb, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    return {model::Status::Error, "inkling2 paged-kv: async uploading boundary ring state failed"};
                soff += rb;
            }
            if (cudaStreamSynchronize(stream_) != cudaSuccess)
                return {model::Status::Error, "inkling2 paged-kv: syncing boundary ring state upload failed"};
        } else {
            cudaStreamSynchronize(stream_);
            for (uint32_t i = 0; i < hdr.n_regions; ++i) {
                if (basalt::core::device_copy(rs.regions[i].dev, buf.data() + reg_src_off[i], rs.regions[i].bytes,
                                              cudaMemcpyHostToDevice) != cudaSuccess)
                    return {model::Status::Error, "inkling2 paged-kv: uploading boundary ring state failed"};
            }
        }
    }
    if (model::Result rr = running_restored(prefix_tokens, head_ptr); !rr.ok()) return rr;

    if (dspark_.on() && hdr.n_dspark_kv > 0) {
        std::vector<core::ConversationKv> dkv;
        dkv.reserve(hdr.n_dspark_kv);
        for (uint32_t i = 0; i < hdr.n_dspark_kv; ++i) {
            PagedSnapKvHeader kh{};
            if (off + sizeof(kh) > buf.size()) return {model::Status::Error, "inkling2 paged-kv: truncated drafter header"};
            std::memcpy(&kh, buf.data() + off, sizeof(kh));
            off += sizeof(kh);
            if (off + kh.k_bytes + kh.v_bytes + kh.k_scale_bytes + kh.v_scale_bytes > buf.size())
                return {model::Status::Error, "inkling2 paged-kv: truncated drafter KV"};
            core::ConversationKv item;
            item.format = kh.format;
            item.page_size = kh.page_size;
            item.heads = kh.heads;
            item.head_dim = kh.head_dim;
            item.cells = kh.cells;
            item.k.resize_for_overwrite((size_t) kh.k_bytes);
            item.v.resize_for_overwrite((size_t) kh.v_bytes);
            item.k.visit(0, (size_t) kh.k_bytes, [&](uint8_t* dst, size_t n, size_t at) {
                std::memcpy(dst, buf.data() + off + at, n); return true;
            });
            off += (size_t) kh.k_bytes;
            item.v.visit(0, (size_t) kh.v_bytes, [&](uint8_t* dst, size_t n, size_t at) {
                std::memcpy(dst, buf.data() + off + at, n); return true;
            });
            off += (size_t) kh.v_bytes;
            if (kh.k_scale_bytes > 0) {
                item.k_scale.resize_for_overwrite((size_t) kh.k_scale_bytes);
                item.k_scale.visit(0, (size_t) kh.k_scale_bytes, [&](uint8_t* dst, size_t n, size_t at) {
                    std::memcpy(dst, buf.data() + off + at, n); return true;
                });
                off += (size_t) kh.k_scale_bytes;
            }
            if (kh.v_scale_bytes > 0) {
                item.v_scale.resize_for_overwrite((size_t) kh.v_scale_bytes);
                item.v_scale.visit(0, (size_t) kh.v_scale_bytes, [&](uint8_t* dst, size_t n, size_t at) {
                    std::memcpy(dst, buf.data() + off + at, n); return true;
                });
                off += (size_t) kh.v_scale_bytes;
            }
            dkv.push_back(std::move(item));
        }
        size_t idx = 0;
        if (!dspark_.restore_cells(dkv, idx, prefix_tokens, stream_))
            return {model::Status::Error, "inkling2 paged-kv: restoring drafter snapshot failed"};
    }
    stale_ = false;
    stream_dirty_ = true;
    count_backed();
    return {};
}

void Session::paged_prefix_commit(const int32_t* tokens, int64_t n_tokens) {
    if (!m_.paged_kv() || !m_.paged_mgr() || !tokens || stale_ || m_.wedged()) return;
    const int64_t avail = std::min<int64_t>(n_tokens, (int64_t) hist_.size());
    const int64_t pos = (avail / kKvBlockSize) * kKvBlockSize;
    if (pos < kKvBlockSize || pos > (int64_t) hist_.size() || (int64_t) hist_.size() - pos > kWindowRows) return;
    // Fast path: if this exact prefix already has a BoundarySnapshot in the Radix Trie, skip GPU->Host DMA
    // and only deduplicate/commit blocks in memory (~10 us vs ~5-200 ms).
    if (m_.paged_mgr()->has_snapshot(tokens, pos)) {
        m_.paged_mgr()->commit_prefix(seq_id_, tokens, pos, nullptr);
        std::vector<int32_t> canon_bt = m_.paged_mgr()->block_table(seq_id_);
        if (canon_bt != host_bt_) {
            host_bt_ = std::move(canon_bt);
            std::string dummy;
            (void) upload_block_table(dummy);
        }
        return;
    }
    const core::OnDevice on(m_.device());

    core::RunningState rs;
    if (!running_state(pos, /*save=*/true, rs).ok()) return;
    std::vector<core::ConversationKv> dkv;
    if (dspark_.on() && !dspark_.save_cells(dkv, pos, stream_)) return;

    size_t total_reg_bytes = 0;
    size_t total = sizeof(PagedSnapHeader) + rs.head.size();
    for (const auto& reg : rs.regions) {
        total_reg_bytes += reg.bytes;
        total += sizeof(uint64_t) + reg.bytes;
    }
    for (const auto& item : dkv) total += sizeof(PagedSnapKvHeader) + item.k.size() + item.v.size() + item.k_scale.size() + item.v_scale.size();

    auto payload = std::make_shared<std::vector<uint8_t>>(total);
    uint8_t* dst = payload->data();
    size_t off = 0;
    PagedSnapHeader hdr;
    hdr.pos = pos;
    hdr.head_bytes = (uint32_t) rs.head.size();
    hdr.n_regions = (uint32_t) rs.regions.size();
    hdr.n_dspark_kv = (uint32_t) dkv.size();
    std::memcpy(dst + off, &hdr, sizeof(hdr));
    off += sizeof(hdr);
    if (!rs.head.empty()) {
        std::memcpy(dst + off, rs.head.data(), rs.head.size());
        off += rs.head.size();
    }
    {
        const std::lock_guard<std::mutex> stage_lk(sh_->snap_stage_mu);
        uint8_t* stage = sh_->ensure_snap_stage(total_reg_bytes);
        if (stage) {
            size_t soff = 0;
            for (const auto& reg : rs.regions) {
                if (cudaMemcpyAsync(stage + soff, reg.dev, reg.bytes, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) return;
                soff += reg.bytes;
            }
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return;
            soff = 0;
            for (const auto& reg : rs.regions) {
                const uint64_t rb = (uint64_t) reg.bytes;
                std::memcpy(dst + off, &rb, sizeof(rb));
                off += sizeof(rb);
                std::memcpy(dst + off, stage + soff, reg.bytes);
                off += reg.bytes;
                soff += reg.bytes;
            }
        } else {
            cudaStreamSynchronize(stream_);
            for (const auto& reg : rs.regions) {
                const uint64_t rb = (uint64_t) reg.bytes;
                std::memcpy(dst + off, &rb, sizeof(rb));
                off += sizeof(rb);
                if (basalt::core::device_copy(dst + off, reg.dev, reg.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return;
                off += reg.bytes;
            }
        }
    }
    for (const auto& item : dkv) {
        PagedSnapKvHeader kh;
        kh.format = item.format;
        kh.page_size = item.page_size;
        kh.heads = item.heads;
        kh.head_dim = item.head_dim;
        kh.cells = item.cells;
        kh.k_bytes = (uint64_t) item.k.size();
        kh.v_bytes = (uint64_t) item.v.size();
        kh.k_scale_bytes = (uint64_t) item.k_scale.size();
        kh.v_scale_bytes = (uint64_t) item.v_scale.size();
        std::memcpy(dst + off, &kh, sizeof(kh));
        off += sizeof(kh);
        item.k.visit(0, item.k.size(), [&](const uint8_t* src_p, size_t n, size_t at) {
            std::memcpy(dst + off + at, src_p, n); return true;
        });
        off += item.k.size();
        item.v.visit(0, item.v.size(), [&](const uint8_t* src_p, size_t n, size_t at) {
            std::memcpy(dst + off + at, src_p, n); return true;
        });
        off += item.v.size();
        if (item.k_scale.size() > 0) {
            item.k_scale.visit(0, item.k_scale.size(), [&](const uint8_t* src_p, size_t n, size_t at) {
                std::memcpy(dst + off + at, src_p, n); return true;
            });
            off += item.k_scale.size();
        }
        if (item.v_scale.size() > 0) {
            item.v_scale.visit(0, item.v_scale.size(), [&](const uint8_t* src_p, size_t n, size_t at) {
                std::memcpy(dst + off + at, src_p, n); return true;
            });
            off += item.v_scale.size();
        }
    }

    core::BoundarySnapshot snap;
    snap.pos = pos;
    snap.payload = std::move(payload);
    m_.paged_mgr()->commit_prefix(seq_id_, tokens, pos, &snap);
    std::vector<int32_t> canon_bt = m_.paged_mgr()->block_table(seq_id_);
    if (canon_bt != host_bt_) {
        host_bt_ = std::move(canon_bt);
        std::string dummy;
        (void) upload_block_table(dummy);
    }
}

// The RAM experts want the card back (InklingModel::copy_room_wanted), this slot's caches grown to `positions` first.
uint64_t Session::kv_room_wanted(int64_t positions) {
    const int64_t target = std::min<int64_t>(m_.context(), (positions + kv_step() - 1) / kv_step() * kv_step());
    return m_.copy_room_wanted(m_.held_free(m_.elastic_keep()) + (target > backed_ ? grow_bytes(target, positions) : 0));
}

// Caches gave room back (idle conversations left VRAM, a request's start trimmed its cells): the copies come back while
// the card has room.
void Session::kv_room_take() {
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());   // between windows
    const uint64_t keep = m_.held_free(m_.elastic_keep());
    if (m_.wedged() || m_.room() <= keep || m_.copy_room_wanted(keep) == 0 || !feed_heat()) return;
    const int64_t before = m_.card_copies();
    m_.promote(keep);
    m_.note_shortage("caches gave room back");
    m_.log_copy_change("caches gave room back", before);
}

// ---- the console's experts: a lookup is a hit when its expert is on a GPU (the main card or the peer). With every expert
// resident that is each window's rows times the experts a row takes at each of its visits; with a spill the card's running
// counts say which experts the lookups went to, and those whose experts are in RAM are no hits
Session::ExpertCounts Session::expert_counts() const {
    if (!m_.has_spill() || !ex_tally_) return {lookups_, lookups_, 0, 0};
    if (!refresh_tally()) return {lookups_, lookups_, 0, 0};
    uint64_t loan = 0;
    const CardShare sh = lookup_share(tally_h_, loan);
    return {(int64_t) (sh.card + sh.peer), (int64_t) sh.all, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    std::vector<CardExperts> out;   // each card its layers' (the layer split spills none)
    for (int c = 0; c < m_.cards(); ++c) {
        CardExperts ce{m_.card_device(c), 0, 0};
        for (int l = 0; l < g_.n_layers; ++l)
            if (m_.card_of(l) == c) {
                ce.slots += g_.n_expert - m_.layer(l).n_spill;
                ce.bytes += (uint64_t) (g_.n_expert - m_.layer(l).n_spill) * m_.layer(l).expert_stride;
            }
        out.push_back(ce);
    }
    return out;
}

double Session::off_card_expert_share() const {
    if (!m_.has_spill() || expert_pairs() <= 0) return 0.0;
    int64_t off = m_.spill().spilled - m_.card_copies();
    for (int l = 0; l < g_.n_layers; ++l) off -= m_.peer_n(l);
    return std::clamp((double) off / (double) expert_pairs(), 0.0, 1.0);
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    if (!refresh_tally()) return false;
    map_.take(tally_h_, g_.n_expert, total, homes, routed);
    return true;
}

std::string Session::info_words() const {
    const std::string n = std::to_string(expert_pairs() - m_.spill().spilled);
    uint64_t ram = 0;
    for (int l = 0; l < g_.n_layers; ++l) ram += (uint64_t) m_.layer(l).n_spill * m_.layer(l).expert_stride;
    return "expert_slots=" + n + " expert_slots_primary=" + n + " ram_experts_mib=" + std::to_string(ram >> 20) + (m_.cache_nvfp4() ? " kv=nvfp4 " : m_.cache_int8() ? " kv=int8 " : m_.cache_fp8() ? " kv=fp8 " : " kv=fp16 ") +
           program::spill_words({0, expert_pairs(), 0});
}

}  // namespace basalt::models::inkling2
