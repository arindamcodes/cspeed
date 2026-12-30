// src/models/gemma4/session_forward.cpp - a Gemma 4 session's forward: a call's staging, the window's graph, the layers'
// body, the drafter's chain and the draw.
#include "models/gemma4/session_internal.hpp"

#include "basalt/core/device_take.hpp"

namespace basalt::models::gemma4 {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

// The full layers' launch bound: a power of two at least the keys of the call's last position.
int64_t Session::full_keys_of(int64_t last) {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return k;
}

// A call's tokens and positions to the card (pos0.., or every row's own in `positions`); returns the full layers'
// launch bound.
int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions, const bk::WindowSegs* wsegs) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    int64_t last = 0;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
        last = std::max<int64_t>(last, io[R + i]);
    }
    cudaMemcpyAsync(x_->io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, stream_);
    if (wsegs && sh_->at_h && sh_->at_d) {
        *sh_->at_h = *wsegs;
        cudaMemcpyAsync(sh_->at_d, sh_->at_h, sizeof(bk::WindowSegs), cudaMemcpyHostToDevice, stream_);
    }
    cudaEventRecord(stage_ev_[slot], stream_);
    return full_keys_of(last);
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    TierExperts* ex = m_.experts();
    if (ex && !ex->begin_window(stream_, err)) return false;
    const bool ok = launch_window(tokens, rows, pos0, head, err);
    if (ex) {
        ex->issue_copies();
        ex->end_window(rows, stream_);
    }
    return ok && (!ex || !ex->failed(err));
}

bool Session::launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    const int64_t keys = stage(tokens, rows, pos0, nullptr);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_layers;
    // Fast Single-Row / Solo Cascade path during post-prefix admission (eliminates slow 120K attn_mma_kernel!).
    if (!view_ && x_ == sh_.get() && shared_prefix_id_ != 0 && shared_prefix_len_ >= 256 && pos0 >= shared_prefix_len_ &&
        m_.kv_type() == KvType::F8 && sh_->cascade_h && sh_->cascade_d) {
        int full_l = -1;
        for (int l = 0; l < g_.n_layers; ++l)
            if (!g_.swa[(size_t) l] && g_.shape(l).one && g_.shape(l).hd == 512) {
                full_l = l;
                break;
            }
        if (full_l >= 0) {
            bool found = false;
            int32_t pkeys = 0;
            {
                const std::lock_guard<std::mutex> lk(m_.vram_prefix_mu());
                for (const auto& ent : m_.vram_prefixes()) {
                    if (ent.prefix_id == shared_prefix_id_ && !ent.cascade_kv.empty()) {
                        pkeys = (int32_t) (std::min<int64_t>({shared_prefix_len_, pos0, ent.cascade_kv[0].n_keys}) & ~(int64_t) 31);
                        if (pkeys >= 256) {
                            std::fill(sh_->cascade_k_i8.begin(), sh_->cascade_k_i8.end(), nullptr);
                            std::fill(sh_->cascade_v_t_fp8.begin(), sh_->cascade_v_t_fp8.end(), nullptr);
                            for (const auto& fc : ent.cascade_kv) {
                                if (fc.layer >= 0 && fc.layer < g_.n_layers) {
                                    sh_->cascade_k_i8[(size_t) fc.layer * kMaxCascadeGroups] = fc.k_i8;
                                    sh_->cascade_v_t_fp8[(size_t) fc.layer * kMaxCascadeGroups] = fc.v_t_fp8;
                                }
                            }
                            found = true;
                        }
                        break;
                    }
                }
            }
            if (found) {
                const LayerShape fs = g_.shape(full_l);
                const int G = fs.n_head / fs.n_kv;
                const int tiles = (rows * G + kCascadeBM - 1) / kCascadeBM;
                CascadePlan& cp = *sh_->cascade_h;
                cp = CascadePlan{};
                cp.n_groups = 1;
                cp.total_tiles = tiles;
                cp.has_independent = 0;
                cp.groups[0] = {0, rows, pkeys, 0};
                cp.seg_prefix_keys[0] = pkeys;
                for (int r = 0; r < rows; ++r) cp.row_ids[r] = (int16_t) r;
                for (int t = 0; t < tiles; ++t) cp.tiles[t] = {0, (uint16_t) t};
                cudaMemcpyAsync(sh_->cascade_d, sh_->cascade_h, sizeof(CascadePlan), cudaMemcpyHostToDevice, stream_);
                sh_->cascade_total_tiles = tiles;
                sh_->cascade_swa_tiles = 0;
                const int base_ctas = std::max(1, tiles * fs.n_kv);
                sh_->cascade_prefix_splits = std::clamp(std::max(1, 376 / base_ctas), 1,
                                                        std::min(kCascadePrefixSplitsMax, std::max(1, pkeys >> 5)));
                const int64_t max_tail = (pos0 + rows - 1) - pkeys + 1;
                sh_->cascade_tail_splits = max_tail <= 256 ? 1 : (max_tail <= 1024 ? 4 : 8);
                sh_->cascade_has_independent = false;
                solo_cascade_ = true;
                body(rows, head, keys, logits_, tap_);
                solo_cascade_ = false;
                return check(err);
            }
        }
    }
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.launch(stream_, err) && check(err);
    if (direct_.insert(key).second) {   // a shape's first window runs direct
        body(rows, head, keys, logits_, tap_);
        return check(err);
    }
    core::CapturedGraph gr;
    if (!gr.begin(stream_, err)) return false;
    body(rows, head, keys, logits_, tap_);
    if (!gr.end(stream_, err)) return false;
    if (!gr.launch(stream_, err)) return false;
    graphs_.emplace(key, std::move(gr));
    return check(err);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The caches of layer l for the rows of the call: the batch window's segments (via slot-agnostic device tables),
// or this session's own.
KvSegs Session::kv_segs(int l) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) l];
        return s;
    }
    s.at_d = sh_->at_d;
    s.c_d = sh_->seg_kv_d + (size_t) l * bk::kWindowSegsMax;
    return s;
}

// Single-launch attention over all `rows` rows (attn_scr is sized for R rows and KvSegs uses device tables).
void Session::attn_rows(const Attn& a, int64_t, int rows) {
    attn_decode(a, rows, stream_);
}

void Session::product(const Mat& m, float* y, int64_t ld_y, int rows) {
    wg::Call c;
    c.fmt = m.fmt;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
    c.n = 1;
    wg::gemm(c, x_->act, rows, x_->ws, stream_);
}

// The layers and the head over `rows` rows (tokens and positions staged): every row's final normed state into x.xn
// (and `tap`, when set: the drafter's input), the head over the last `head` rows into `logits` ([head][V], softcapped).
void Session::body(int rows, int head, int64_t full_keys, float* logits, float* tap) {
    namespace fp8 = basalt::prefill::fp8;
    namespace fp4 = basalt::prefill::fp4;
    constexpr int kTypeMxfp8 = 46;
    Shared& x = *x_;
    const int E = g_.n_embd;
    const int64_t F = m_.n_ff_pad();
    const int32_t* tok = x.io;
    const int32_t* pos = x.io + x.R;
    const bool use_fp8 = (rows >= 32) && ((E % 128) == 0) && ((F % 128) == 0);
    bk::PdlScope pdl(true, true);
    embed_rows(m_.embedding(), tok, rows, E, g_.embed_scale, x.x, stream_);
    if (!use_fp8) wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        const int64_t qd = (int64_t) s.n_head * s.hd, kd = (int64_t) s.n_kv * s.hd;
        const bool layer_fp8 = use_fp8 && ((w.q.rows % 128) == 0) && ((w.k.rows % 128) == 0) &&
                               (s.one || (w.v.rows % 128) == 0) && ((qd % 64) == 0);
        if (layer_fp8) {
            fp8::rms_norm_quantize(x.x, w.attn_norm, g_.rms_eps, rows, E, x.act, nullptr, stream_);
            const fp8::Segment qkv[3] = {{w.q.w, w.q.rows, w.q.scale, x.q, qd},
                                         {w.k.w, w.k.rows, w.k.scale, x.k, kd},
                                         {w.v.w, w.v.rows, w.v.scale, x.v, kd}};
            fp8::gemm_segmented(qkv, s.one ? 2 : 3, E, x.act, rows, fp8::Epilogue::Store, stream_);
        } else {
            if (use_fp8) wg::norm_pack(x.x, w.attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = E;
            c.m[0] = {w.q.w, w.q.rows, w.q.scale, x.q, qd};
            c.m[1] = {w.k.w, w.k.rows, w.k.scale, x.k, kd};
            c.n = 2;
            if (!s.one) {
                c.m[2] = {w.v.w, w.v.rows, w.v.scale, x.v, kd};
                c.n = 3;
            }
            wg::gemm(c, x.act, rows, x.ws, stream_);
        }
        Prep p;
        p.q = x.q, p.k = x.k, p.v = x.v, p.ldq = qd, p.ldk = kd, p.ldv = kd;
        p.pos = pos;
        p.q_norm = w.q_norm, p.k_norm = w.k_norm, p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = s;
        p.kv_type = m_.kv_type();
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        attn_prep(p, rows, stream_);
        Attn a;
        a.q = x.qp, a.pos = pos, a.k_norm = w.k_norm, a.rope = w.rope, a.sh = s, a.kv_type = m_.kv_type();
        a.kv = p.kv;
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr;
        if (layer_fp8) a.out = x.q;
        else a.act = x.act;
        const bool use_cascade = (view_ || solo_cascade_) && !s.window && s.one && s.hd == 512 && m_.kv_type() == KvType::F8 &&
                                 sh_->cascade_total_tiles > 0 && sh_->cascade_d &&
                                 sh_->cascade_k_i8[(size_t) l * kMaxCascadeGroups] != nullptr;
        const bool use_swa = view_ && s.window > 0 && !s.one && s.hd == 256 && m_.kv_type() == KvType::F8 && view_->n >= 4;
        if (use_cascade) {
            CascadeAttn ca;
            ca.base = a;
            ca.plan_d = sh_->cascade_d;
            ca.total_tiles = sh_->cascade_total_tiles;
            ca.prefix_splits = sh_->cascade_prefix_splits;
            ca.tail_splits = sh_->cascade_tail_splits;
            ca.n_segs = view_ ? view_->n : 1;
            if (view_) {
                int msr = 1;
                for (int i = 0; i < view_->n; ++i) msr = std::max(msr, view_->w.segs[(size_t) i].rows);
                ca.max_seg_rows = msr;
            } else {
                ca.max_seg_rows = rows;
            }
            ca.has_independent = sh_->cascade_has_independent;
            for (int g = 0; g < kMaxCascadeGroups; ++g) {
                ca.k_i8[g] = sh_->cascade_k_i8[(size_t) l * kMaxCascadeGroups + g];
                ca.v_t_fp8[g] = sh_->cascade_v_t_fp8[(size_t) l * kMaxCascadeGroups + g];
            }
            attn_decode_cascade(ca, rows, stream_);
        } else if (use_swa) {
            int max_seg_rows = 1;
            for (int i = 0; i < view_->n; ++i) max_seg_rows = std::max(max_seg_rows, view_->w.segs[(size_t) i].rows);
            if (sh_->cascade_swa_tiles > 0 && sh_->cascade_d) {
                attn_decode_swa_cascade(a, rows, view_->n, max_seg_rows, sh_->cascade_d, sh_->cascade_swa_tiles, stream_);
            } else {
                attn_decode_swa(a, rows, view_->n, max_seg_rows, stream_);
            }
        } else {
            attn_rows(a, qd, rows);
        }
        if (layer_fp8) {
            fp8::quantize(x.q, rows, qd, qd, x.act, stream_);
            fp8::gemm(w.o.w, E, qd, w.o.scale, x.act, rows, x.tmp, E, fp8::Epilogue::Store, stream_);
        } else {
            product(w.o, x.tmp, E, rows);
        }
        // the MLP
        add_norm(x.x, x.tmp, w.post_attn, g_.rms_eps, rows, E, stream_);
        if (use_fp8 && !m_.mlp_nvfp4()) {
            fp8::rms_norm_quantize(x.x, w.ffn_norm, g_.rms_eps, rows, E, x.act, nullptr, stream_);
            const fp8::Segment gu[2] = {{w.gate.w, w.gate.rows, w.gate.scale, x.g, F},
                                        {w.up.w, w.up.rows, w.up.scale, x.u, F}};
            fp8::gemm_segmented(gu, 2, E, x.act, rows, fp8::Epilogue::Store, stream_);
            gelu_mul(x.g, x.u, rows, g_.n_ff, F, F, x.g, stream_);
            fp8::quantize(x.g, rows, F, F, x.act, stream_);
            fp8::gemm(w.down.w, E, F, w.down.scale, x.act, rows, x.mlp, E, fp8::Epilogue::Store, stream_);
        } else {
            wg::norm_pack(x.x, w.ffn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
            {
                wg::Call c;
                c.fmt = w.gate.fmt;
                c.K = E;
                c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, x.g, F};
                c.m[1] = {w.up.w, w.up.rows, w.up.scale, x.u, F};
                c.n = 2;
                wg::gemm(c, x.act, rows, x.ws, stream_);
            }
            gelu_pack(x.g, x.u, rows, g_.n_ff, F, F, x.act, stream_);
            product(w.down, x.mlp, E, rows);
        }
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = g_.rms_eps;
        if (g_.moe()) {   // the router reads the residual unweighted-normed; the experts its pre_ffw2 norm
            TierExperts& ex = *m_.experts();
            const bool off = ex.off_card();
            const bool use_fp4_moe = (rows >= 64) && !off && (w.gu_type != kTypeMxfp8) && (x.a4x != nullptr);
            if (use_fp4_moe) {
                const int NE = g_.n_expert, k = g_.n_used, Fe = g_.n_ff_exp, P = rows * k;
                bk::rms_norm_rows(x.x, m_.ones(), rows, E, g_.rms_eps, x.xr, stream_);
                if ((E % 32) == 0 && ((((uintptr_t) x.xr | (uintptr_t) w.router) & 15) == 0))
                    router_gemm_tf32(x.xr, w.router, x.rlog, rows, NE, E, stream_);
                else
                    bk::f32_rows_dot(x.xr, w.router, x.rlog, rows, NE, E, stream_);
                bk::RouterArgs ra;
                ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = 1.f, ra.gate = bk::RouterGate::Softmax;
                bk::router_select(x.rlog, nullptr, rows, ra, x.ids, x.rw, stream_);
                bk::rms_norm_rows(x.x, w.pre_ffw2, rows, E, g_.rms_eps, x.xn, stream_);
                bk::moe_sort(x.ids, rows, k, NE, x.sort_scr, x.bounds, x.fp4_tok, x.fp4_dst, x.fp4_exp, stream_);
                const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, Fe);
                fp4::plan_blocks(x.bounds, NE, x.tile_off, x.blk_off, stream_);
                fp4::quantize_tokens(x.xn, rows, E, E, x.a4x, x.gsx, stream_, true);
                fp4::Product up;
                up.blobs = ex.tab(l), up.blk_off = x.blk_off, up.blocks = fp4::max_blocks(P, NE), up.n = NE;
                up.w_rows = 2 * Fe, up.w_cols = E, up.a4 = x.a4x, up.gs = x.gsx, up.bounds = x.bounds;
                up.ids = x.fp4_tok, up.tokens = rows, up.swiglu = true, up.gelu = true, up.tail_off = L.bytes - 16;
                up.dst = x.moe_h, up.ld_dst = Fe, up.two = true;
                fp4::run(up, stream_);
                fp4::quantize(x.moe_h, nullptr, x.bounds, x.tile_off, NE, x.a4h, x.gsh, Fe, Fe, P, stream_, true);
                fp4::Product dn = up;
                dn.swiglu = false, dn.gelu = false, dn.ids = nullptr, dn.w_off = L.down_off, dn.w_rows = E, dn.w_cols = Fe;
                dn.a4 = x.a4h, dn.gs = x.gsh, dn.tile_off = x.tile_off, dn.dst = x.ex_rows, dn.dst_ids = x.fp4_dst, dn.ld_dst = E;
                fp4::run(dn, stream_);
            } else {
                moe_inputs(x.x, w.pre_ffw2, g_.rms_eps, rows, E, x.xr, x.xq, stream_);
                bk::RouterArgs ra;
                ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = g_.n_used, ra.weight_scale = 1.f, ra.gate = bk::RouterGate::Softmax;
                bk::router(x.xr, w.router, nullptr, rows, ra, x.rlog, x.ids, x.rw, stream_);
                if (off) ex.ring(l, rows, x.xr, w.pre_ffw2, x.ids, stream_);
                bk::moe_plan(x.ids, rows, g_.n_used, g_.n_expert, ex.tab(l), x.ex_ptr, x.ex_start, x.ex_ng, x.ex_dst, x.ex_tok, stream_);
                bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
                L.gelu = true;
                const int pairs = rows * g_.n_used;
                bk::native_expert_grouped(L, x.ex_ptr, x.ex_start, x.ex_ng, x.ex_dst, x.ex_tok, std::min(pairs, g_.n_expert), pairs,
                                          x.xq, x.ex_scr, x.ex_rows, stream_);
                if (off) ex.merge(l, rows, x.ids, x.ex_rows, stream_);
            }
            fe.experts = x.ex_rows, fe.weights = x.rw, fe.k = g_.n_used, fe.n1 = w.post_ffw1, fe.n2 = w.post_ffw2;
        }
        if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm
            if (!use_fp8) {
                fe.next_w = m_.layer(l + 1).attn_norm;
                fe.act = x.act;
            }
        } else {
            fe.next_w = m_.output_norm(), fe.xn = x.xn;
        }
        ffn_end(fe, rows, E, stream_);
    }
    if (tap) cudaMemcpyAsync(tap, x.xn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (head <= 0) return;
    const Mat& hm = m_.head();
    if (head >= 16 && (hm.K % 64) == 0 && (hm.rows % 128) == 0) {
        fp8::quantize(x.xn + (size_t) (rows - head) * E, head, E, E, x.act, stream_);
        fp8::Segment hs{hm.w, hm.rows, nullptr, logits, (int64_t) g_.n_vocab, hm.scale, g_.softcap};
        fp8::gemm_segmented(&hs, 1, hm.K, x.act, head, fp8::Epilogue::Store, stream_);
    } else {
        wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
        wg::Call c;
        c.fmt = wg::Format::F8;
        c.K = hm.K;
        c.m[0] = {hm.w, hm.rows, nullptr, logits, (int64_t) g_.n_vocab};
        c.m[0].row_scales = hm.scale;
        c.n = 1;
        wg::gemm(c, x.act, head, x.ws, stream_);
        softcap(logits, (int64_t) head * g_.n_vocab, g_.softcap, stream_);
    }
}

void Session::dproduct(const Mat& m, const float* x, int64_t ld_x, float* y, bool row_scales) {
    wg::pack(x, ld_x, m.K, 1, ds_.act, stream_);
    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, row_scales ? nullptr : m.scale, y, m.rows};
    if (row_scales) c.m[0].row_scales = m.scale;
    c.n = 1;
    wg::gemm(c, ds_.act, 1, sh_->ws, stream_);
}

// `n` drafts in a chain (launches only): each step embeds its token beside the state, runs the drafter's layers at the
// anchor's position over the model's caches, draws its pick greedily with its log probability, and hands its state on.
void Session::draft_chain(int n) {
    const DrafterWeights& dw = *m_.drafter();
    const int E = g_.n_embd, DE = dw.n_embd;
    const int32_t* pos = ds_.io;          // the anchor's position: the rotation
    const int32_t* seen = ds_.io + 1;     // the position before it: the keys' range
    bk::PdlScope pdl(true, true);
    for (int j = 0; j < n; ++j) {
        embed_rows(m_.embedding(), ds_.io + 2 + j, 1, E, g_.embed_scale, ds_.in, stream_);
        dproduct(dw.pre, ds_.in, 2 * E, ds_.hs);
        for (const DrafterLayer& w : dw.layers) {
            const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd;
            wg::norm_pack(ds_.hs, w.attn_norm, g_.rms_eps, DE, 1, ds_.act, nullptr, stream_);
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = DE;
            c.m[0] = {w.q.w, w.q.rows, w.q.scale, ds_.q, qd};
            c.n = 1;
            wg::gemm(c, ds_.act, 1, sh_->ws, stream_);
            Prep p;
            p.q = ds_.q, p.ldq = qd, p.pos = pos, p.q_norm = w.q_norm, p.rope = w.rope, p.eps = g_.rms_eps;
            p.sh = w.sh, p.kv_type = m_.kv_type(), p.q_out = ds_.qp, p.q_only = true;
            p.kv.c[0] = caches_[(size_t) w.source];
            attn_prep(p, 1, stream_);
            Attn a;
            a.q = ds_.qp, a.pos = seen, a.k_norm = m_.layer(w.source).k_norm, a.rope = w.rope, a.sh = w.sh;
            a.kv_type = m_.kv_type(), a.kv = p.kv, a.max_keys = w.sh.window > 0 ? w.sh.window : m_.context();
            a.scratch = ds_.attn_scr, a.out = ds_.att;
            attn_decode(a, 1, stream_);
            dproduct(w.o, ds_.att, qd, ds_.tmp);
            add_norm(ds_.hs, ds_.tmp, w.post_attn, g_.rms_eps, 1, DE, stream_);
            wg::norm_pack(ds_.hs, w.ffn_norm, g_.rms_eps, DE, 1, ds_.act, nullptr, stream_);
            wg::Call gu;
            gu.fmt = wg::Format::F8;
            gu.K = DE;
            gu.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, ds_.gt, dw.n_ff_pad};
            gu.m[1] = {w.up.w, w.up.rows, w.up.scale, ds_.up, dw.n_ff_pad};
            gu.n = 2;
            wg::gemm(gu, ds_.act, 1, sh_->ws, stream_);
            gelu_mul(ds_.gt, ds_.up, 1, (int) dw.n_ff_pad, dw.n_ff_pad, dw.n_ff_pad, ds_.h, stream_);
            dproduct(w.down, ds_.h, dw.n_ff_pad, ds_.mlp);
            FfnEnd fe;
            fe.x = ds_.hs, fe.mlp = ds_.mlp, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = g_.rms_eps;
            ffn_end(fe, 1, DE, stream_);
        }
        bk::rms_norm_rows(ds_.hs, dw.out_norm, 1, DE, g_.rms_eps, ds_.xn, stream_);
        dproduct(dw.head, ds_.xn, DE, ds_.logits, true);
        dproduct(dw.post, ds_.xn, DE, ds_.in + E);
        bk::greedy_logprobs(ds_.logits, 1, g_.n_vocab, ds_.io + 3 + j, ds_.lp + (size_t) j * bk::kLogprobStride, ds_.lp_scr,
                            stream_);
    }
}

void Session::draft_batch_chain(int count, int steps, int64_t full_keys) {
    namespace fp8 = basalt::prefill::fp8;
    const DrafterWeights& dw = *m_.drafter();
    Shared::BatchedDrafter& bd = sh_->bd;
    const cudaStream_t st = bd.stream;
    const int E = g_.n_embd, DE = dw.n_embd;
    const int64_t DF = dw.n_ff_pad;
    const bool use_fp8 = (count >= 16);
    auto can_fp8 = [&](const Mat& m) { return use_fp8 && (m.K % 64) == 0 && (m.rows % 128) == 0; };
    auto dprod = [&](const Mat& m, const float* x, int64_t ld_x, float* y, int64_t ld_y, bool row_scales = false) {
        if (can_fp8(m)) {
            fp8::quantize(x, count, m.K, ld_x, bd.act, st);
            fp8::Segment sg{m.w, m.rows, row_scales ? nullptr : m.scale, y, ld_y, row_scales ? m.scale : nullptr, 0.0f};
            fp8::gemm_segmented(&sg, 1, m.K, bd.act, count, fp8::Epilogue::Store, st);
        } else {
            wg::pack(x, ld_x, m.K, count, bd.act, st);
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = m.K;
            c.m[0] = {m.w, m.rows, row_scales ? nullptr : m.scale, y, ld_y};
            if (row_scales) c.m[0].row_scales = m.scale;
            c.n = 1;
            wg::gemm(c, bd.act, count, sh_->ws, st);
        }
    };

    bk::PdlScope pdl(true, true);

    // Step 0: gather each active session's tapped hidden state into bd.in[i, E..2E).
    gather_rows_strided(bd.tap_ptrs_d, count, E, 2 * E, bd.in + E, st);
    for (int j = 0; j < steps; ++j) {
        embed_rows_strided(m_.embedding(), bd.tok_d + (size_t) j * count, count, E, 2 * E, g_.embed_scale, bd.in, st);
        dprod(dw.pre, bd.in, 2 * E, bd.hs, DE);
        for (size_t dl = 0; dl < dw.layers.size(); ++dl) {
            const DrafterLayer& w = dw.layers[dl];
            const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd;
            if (can_fp8(w.q)) {
                fp8::rms_norm_quantize(bd.hs, w.attn_norm, g_.rms_eps, count, DE, bd.act, nullptr, st);
                fp8::gemm(w.q.w, w.q.rows, DE, w.q.scale, bd.act, count, bd.q, qd, fp8::Epilogue::Store, st);
            } else {
                wg::norm_pack(bd.hs, w.attn_norm, g_.rms_eps, DE, count, bd.act, nullptr, st);
                wg::Call c;
                c.fmt = wg::Format::F8;
                c.K = DE;
                c.m[0] = {w.q.w, w.q.rows, w.q.scale, bd.q, qd};
                c.n = 1;
                wg::gemm(c, bd.act, count, sh_->ws, st);
            }
            KvSegs kvs;
            kvs.at_d = bd.at_d;
            kvs.c_d = bd.seg_kv_d + dl * bk::kWindowSegsMax;
            Prep p;
            p.q = bd.q, p.ldq = qd, p.pos = bd.pos_d, p.q_norm = w.q_norm, p.rope = w.rope, p.eps = g_.rms_eps;
            p.sh = w.sh, p.kv_type = m_.kv_type(), p.q_out = bd.qp, p.q_only = true, p.kv = kvs;
            attn_prep(p, count, st);
            Attn a;
            a.q = bd.qp, a.pos = bd.seen_d, a.k_norm = m_.layer(w.source).k_norm, a.rope = w.rope, a.sh = w.sh;
            a.kv_type = m_.kv_type(), a.kv = kvs, a.max_keys = w.sh.window > 0 ? w.sh.window : full_keys;
            a.scratch = bd.attn_scr, a.out = bd.att;
            const bool use_cascade = (w.sh.window == 0) && w.sh.one && w.sh.hd == 512 && m_.kv_type() == KvType::F8 &&
                                     bd.cascade_total_tiles > 0 && bd.cascade_d && bd.cascade_k_i8[0] != nullptr;
            const bool use_swa = (w.sh.window > 0) && !w.sh.one && w.sh.hd == 256 && m_.kv_type() == KvType::F8 && count >= 4;
            if (use_cascade) {
                CascadeAttn ca;
                ca.base = a;
                ca.plan_d = bd.cascade_d;
                ca.total_tiles = bd.cascade_total_tiles;
                ca.prefix_splits = bd.cascade_prefix_splits;
                ca.tail_splits = bd.cascade_tail_splits;
                ca.n_segs = count;
                ca.max_seg_rows = 1;
                ca.has_independent = bd.cascade_has_independent;
                for (int g = 0; g < kMaxCascadeGroups; ++g) {
                    ca.k_i8[g] = bd.cascade_k_i8[g];
                    ca.v_t_fp8[g] = bd.cascade_v_t_fp8[g];
                }
                attn_decode_cascade(ca, count, st);
            } else if (use_swa) {
                if (bd.cascade_swa_tiles > 0 && bd.cascade_d) {
                    attn_decode_swa_cascade(a, count, count, 1, bd.cascade_d, bd.cascade_swa_tiles, st);
                } else {
                    attn_decode_swa(a, count, count, 1, st);
                }
            } else {
                attn_decode(a, count, st);
            }
            dprod(w.o, bd.att, qd, bd.tmp, DE);
            add_norm(bd.hs, bd.tmp, w.post_attn, g_.rms_eps, count, DE, st);
            if (can_fp8(w.gate) && can_fp8(w.up)) {
                fp8::rms_norm_quantize(bd.hs, w.ffn_norm, g_.rms_eps, count, DE, bd.act, nullptr, st);
                const fp8::Segment gu[2] = {{w.gate.w, w.gate.rows, w.gate.scale, bd.gt, DF},
                                            {w.up.w, w.up.rows, w.up.scale, bd.up, DF}};
                fp8::gemm_segmented(gu, 2, DE, bd.act, count, fp8::Epilogue::Store, st);
            } else {
                wg::norm_pack(bd.hs, w.ffn_norm, g_.rms_eps, DE, count, bd.act, nullptr, st);
                wg::Call gu;
                gu.fmt = wg::Format::F8;
                gu.K = DE;
                gu.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, bd.gt, DF};
                gu.m[1] = {w.up.w, w.up.rows, w.up.scale, bd.up, DF};
                gu.n = 2;
                wg::gemm(gu, bd.act, count, sh_->ws, st);
            }
            gelu_mul(bd.gt, bd.up, count, (int) DF, DF, DF, bd.h, st);
            dprod(w.down, bd.h, DF, bd.mlp, DE);
            FfnEnd fe;
            fe.x = bd.hs, fe.mlp = bd.mlp, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = g_.rms_eps;
            ffn_end(fe, count, DE, st);
        }
        bk::rms_norm_rows(bd.hs, dw.out_norm, count, DE, g_.rms_eps, bd.xn, st);
        dprod(dw.head, bd.xn, DE, bd.logits, (int64_t) g_.n_vocab, true);
        if (j + 1 < steps) dprod(dw.post, bd.xn, DE, bd.in + E, 2 * E);
        int32_t* picks_j = bd.tok_d + (size_t) (j + 1) * count;
        bk::greedy_logprobs(bd.logits, count, g_.n_vocab, picks_j,
                            bd.lp + (size_t) j * (size_t) count * bk::kLogprobStride, bd.lp_scr, st);
    }
}

bool Session::draw_setup(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return false;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    sampling_ = sp;
    return true;
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
    if (!draw_setup(r, t0, rows, err, st)) return nullptr;
    bk::sample_tokens(active_logits(), rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::gemma4
