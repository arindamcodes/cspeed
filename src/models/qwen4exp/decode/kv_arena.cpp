// src/models/qwen4exp/decode/kv_arena.cpp - the elastic KV pools.  Read the header first.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/vmm.hpp"   // only what the layout rounds to: the ranges are core::ElasticArray

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <utility>

namespace basalt::core {

namespace {
// the cards' reservoirs by device (set while a start makes its sessions, on its one thread)
std::vector<KvReservoir*>& card_reservoirs() {
    static std::vector<KvReservoir*> by_device;
    return by_device;
}
}  // namespace

void KvArena::set_card_reservoir(int device, KvReservoir* reservoir) {
    if (device < 0) return;
    std::vector<KvReservoir*>& r = card_reservoirs();
    if ((size_t) device >= r.size()) r.resize((size_t) device + 1, nullptr);
    r[(size_t) device] = reservoir;
}

KvArena::~KvArena() { close(); }

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    flat_ = !vmm::supported() || (gran_ = vmm::granularity()) == 0;
    if (flat_) gran_ = 2ull << 20;   // the same rounding as a typical VMM granularity
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    reservoir_ = dev >= 0 && (size_t) dev < card_reservoirs().size() ? card_reservoirs()[(size_t) dev] : nullptr;
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t pb = page_bytes[i];
        Array a;
        a.page_bytes = pb;
        a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
        a.reserved = (pb * (uint64_t) pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
        a.range = std::make_unique<ElasticArray>();
        std::string why;
        // a range the driver would not reserve is not allocated whole instead: the arena is elastic or it is not
        if (!a.range->open(a.reserved, why, 1) || a.range->plain() != flat_) {
            err = flat_ ? std::string(kKvNoVram) + " (no virtual memory management: a KV pool is allocated whole, " +
                              std::to_string(a.reserved >> 20) + " MiB)"
                        : "KvArena: cannot reserve the address range of a KV pool";
            close();
            return false;
        }
        arrays_.push_back(std::move(a));
    }
    return true;
}

void KvArena::set_contents(size_t i, std::vector<uint8_t> bytes) {
    if (i < arrays_.size()) arrays_[i].contents = std::move(bytes);
}

void KvArena::close() {
    if (!arrays_.empty()) cudaDeviceSynchronize();
    arrays_.clear();   // each range gives its backing back (to the reservoir, the pages it took from it)
    cells_ = 0;
    pages_ = 0;
}

uint64_t KvArena::array_bytes(uint64_t page_bytes, uint64_t tail_bytes, int64_t pages, int64_t page_cells, int64_t margin_cells,
                              uint64_t gran, int64_t cells) {
    const auto whole = [gran](uint64_t b) { return (b + gran - 1) / gran * gran; };
    const int64_t want = cells > 0 ? cells + margin_cells : 0;
    const int64_t n = std::min<int64_t>(pages, (want + page_cells - 1) / page_cells);
    if (n == 0) return 0;
    return std::min(whole(page_bytes * (uint64_t) pages + tail_bytes), whole((uint64_t) n * page_bytes + tail_bytes));
}

uint64_t KvArena::need(const Array& a, int64_t cells) const {
    return array_bytes(a.page_bytes, a.tail_bytes, pages_, page_cells_, margin_, gran_, cells);
}

void KvArena::recount() {
    int64_t pages = pages_;
    for (const Array& a : arrays_)
        pages = std::min<int64_t>(pages, (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes));
    cells_ = ring_ && pages >= pages_ ? INT64_MAX / 4 : std::max<int64_t>(pages * page_cells_ - margin_, 0);
}

void KvArena::sync_extents(Array& a) {
    a.extents.clear();
    if (!a.range) return;
    for (const auto& sp : a.range->extent_spans()) a.extents.push_back({sp.first, sp.second});
}

bool KvArena::has_shared() const {
    for (const Array& a : arrays_)
        if (a.range && a.range->has_shared()) return true;
    return false;
}

KvArena::PinnedPrefix::PinnedPrefix(PinnedPrefix&& o) noexcept
    : positions(o.positions), page_cells(o.page_cells), arrays(std::move(o.arrays)), pinned_vram_bytes(o.pinned_vram_bytes) {
    o.positions = 0;
    o.page_cells = 0;
    o.pinned_vram_bytes = 0;
}

KvArena::PinnedPrefix& KvArena::PinnedPrefix::operator=(PinnedPrefix&& o) noexcept {
    if (this != &o) {
        release();
        positions = o.positions;
        page_cells = o.page_cells;
        arrays = std::move(o.arrays);
        pinned_vram_bytes = o.pinned_vram_bytes;
        o.positions = 0;
        o.page_cells = 0;
        o.pinned_vram_bytes = 0;
    }
    return *this;
}

KvArena::PinnedPrefix::~PinnedPrefix() { release(); }

void KvArena::PinnedPrefix::release() {
    for (PinnedArray& pa : arrays) {
        if (pa.tail_dev != nullptr) {
            const OnDevice on(pa.device);
            (void) cudaFree(pa.tail_dev);
            pa.tail_dev = nullptr;
        }
        pa.extents.clear();
    }
    arrays.clear();
    positions = 0;
    page_cells = 0;
    pinned_vram_bytes = 0;
}

bool KvArena::pin_prefix(int64_t positions, PinnedPrefix& out, std::string& err) {
    out.release();
    if (flat_ || ring_ || arrays_.empty() || page_cells_ <= 0 || positions < page_cells_) return false;
    int dev = -1;
    (void) cudaGetDevice(&dev);
    const int64_t whole_pages = positions / page_cells_;
    const int64_t pages = std::min<int64_t>(pages_, (positions + page_cells_ - 1) / page_cells_);
    out.positions = positions;
    out.page_cells = page_cells_;
    out.arrays.resize(arrays_.size());
    uint64_t total_vram = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        Array& a = arrays_[i];
        if (!a.contents.empty() || !a.range) { out.release(); return false; }
        PinnedArray& pa = out.arrays[i];
        pa.page_bytes = a.page_bytes;
        pa.tail_bytes_cfg = a.tail_bytes;
        pa.device = dev;
        const uint64_t limit_bytes = (uint64_t) whole_pages * a.page_bytes;
        pa.shared_bytes = a.range->pin_prefix(limit_bytes, pa.extents, err);
        if (!err.empty()) { out.release(); return false; }
        total_vram += pa.shared_bytes;
        const uint64_t want = (uint64_t) pages * a.page_bytes + a.tail_bytes;
        const uint64_t end = std::min<uint64_t>(want, a.mapped());
        if (end > pa.shared_bytes) {
            pa.tail_copy_bytes = end - pa.shared_bytes;
            if (cudaMalloc(&pa.tail_dev, (size_t) pa.tail_copy_bytes) != cudaSuccess ||
                cudaMemcpyAsync(pa.tail_dev, a.range->data() + pa.shared_bytes, (size_t) pa.tail_copy_bytes,
                                cudaMemcpyDeviceToDevice) != cudaSuccess) {
                err = std::string("KvArena::pin_prefix tail copy: ") + cudaGetErrorString(cudaGetLastError());
                out.release();
                return false;
            }
            total_vram += pa.tail_copy_bytes;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("KvArena::pin_prefix sync: ") + cudaGetErrorString(cudaGetLastError());
        out.release();
        return false;
    }
    out.pinned_vram_bytes = total_vram;
    return true;
}

bool KvArena::attach_pinned_prefix(const PinnedPrefix& in, std::string& err) {
    if (flat_ || ring_ || arrays_.size() != in.arrays.size() || arrays_.empty() || page_cells_ != in.page_cells)
        return false;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        Array& a = arrays_[i];
        const PinnedArray& pa = in.arrays[i];
        if (a.page_bytes != pa.page_bytes || a.tail_bytes != pa.tail_bytes_cfg || !a.contents.empty() || !a.range)
            return false;
        if (!pa.extents.empty()) {
            const uint64_t got = a.range->attach_pinned(pa.extents, reservoir_, err);
            if (got != pa.shared_bytes) return false;
        } else {
            a.range->trim(0, reservoir_);
        }
        sync_extents(a);
    }
    recount();
    return true;
}

bool KvArena::copy_pinned_tail(const PinnedPrefix& in, std::string& err) {
    if (arrays_.size() != in.arrays.size() || arrays_.empty()) {
        err = "KvArena::copy_pinned_tail: incompatible arenas";
        return false;
    }
    for (size_t i = 0; i < arrays_.size(); ++i) {
        const Array& a = arrays_[i];
        const PinnedArray& pa = in.arrays[i];
        if (pa.tail_copy_bytes == 0 || pa.tail_dev == nullptr) continue;
        if (pa.shared_bytes + pa.tail_copy_bytes > a.mapped()) {
            err = "KvArena::copy_pinned_tail: target arena under-backed";
            return false;
        }
        const cudaError_t e = cudaMemcpyAsync(a.range->data() + pa.shared_bytes, pa.tail_dev,
                                              (size_t) pa.tail_copy_bytes, cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) {
            err = std::string("KvArena::copy_pinned_tail: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool KvArena::share_prefix_from(KvArena& src, int64_t positions, std::string& err) {
    if (flat_ || src.flat_ || ring_ || src.ring_ || arrays_.size() != src.arrays_.size() || arrays_.empty() ||
        page_cells_ <= 0 || page_cells_ != src.page_cells_ || positions < page_cells_)
        return false;
    const int64_t whole_pages = positions / page_cells_;
    bool any = false;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        Array& dst_a = arrays_[i];
        Array& src_a = src.arrays_[i];
        if (dst_a.page_bytes != src_a.page_bytes || dst_a.tail_bytes != src_a.tail_bytes || !dst_a.contents.empty() ||
            !src_a.contents.empty())
            return false;
        const uint64_t limit_bytes = (uint64_t) whole_pages * dst_a.page_bytes;
        const uint64_t got = dst_a.range->share_prefix_from(*src_a.range, limit_bytes, err);
        sync_extents(dst_a);
        if (got > 0) any = true;
    }
    recount();
    return any;
}

bool KvArena::copy_tail_from(const KvArena& src, int64_t positions, std::string& err) {
    if (arrays_.size() != src.arrays_.size() || arrays_.empty() || page_cells_ <= 0) {
        err = "KvArena::copy_tail_from: incompatible arenas";
        return false;
    }
    const int64_t pages = std::min<int64_t>(pages_, (positions + page_cells_ - 1) / page_cells_);
    for (size_t i = 0; i < arrays_.size(); ++i) {
        const Array& dst_a = arrays_[i];
        const Array& src_a = src.arrays_[i];
        const uint64_t shared = dst_a.range ? dst_a.range->shared_bytes() : 0;
        const uint64_t want = (uint64_t) pages * dst_a.page_bytes + dst_a.tail_bytes;
        const uint64_t end = std::min<uint64_t>(want, std::min<uint64_t>(dst_a.mapped(), src_a.mapped()));
        if (end <= shared) continue;
        const cudaError_t e = cudaMemcpyAsync(dst_a.range->data() + shared, src_a.range->data() + shared,
                                              (size_t) (end - shared), cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) {
            err = std::string("KvArena::copy_tail_from: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool KvArena::prepare_write_at(int64_t pos, std::string& err) {
    if (flat_ || !has_shared()) return true;
    const int64_t whole_pages = pos > 0 ? pos / page_cells_ : 0;
    for (Array& a : arrays_) {
        if (!a.range || !a.range->has_shared()) continue;
        const uint64_t cut_bytes = pos <= 0 ? 0 : (uint64_t) whole_pages * a.page_bytes;
        if (!a.range->unshare_from(cut_bytes, err, reservoir_)) return false;
        sync_extents(a);
    }
    recount();
    return true;
}

uint64_t KvArena::mapped_bytes() const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.range ? a.range->owned_backed() : a.mapped();
    return b;
}

uint64_t KvArena::bytes_for(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += need(a, cells);
    return b;
}

uint64_t KvArena::grow_bytes(int64_t cells) const {
    if (flat_) return 0;   // already backed
    uint64_t b = 0;
    for (const Array& a : arrays_) b += std::max(need(a, cells), a.mapped()) - a.mapped();
    return b;
}

bool KvArena::map(int64_t cells, std::string& err) {
    bool any = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        for (uint64_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            uint64_t end = want;
            const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
            for (int64_t c = step; c > 0 && c < max_cells(); c += step)
                if (need(a, c) > at) { end = std::min(end, need(a, c)); break; }
            uint8_t* const base = a.range->data();
            // the range backs [at, end) and zeroes it (a flat range is backed already: it is zeroed here)
            std::string why;
            if (!flat_ && !a.range->ensure(end, 0, why, nullptr, reservoir_)) {
                (void) cudaGetLastError();
                recount();
                if (!a.range->out_of_memory()) {
                    err = "backing new KV pages failed: " + why;
                    return false;
                }
                size_t fb = 0, tb = 0;
                (void) basalt::core::gpu_mem_info(&fb, &tb);
                err = std::string(kKvNoVram) + " (" + std::to_string(fb >> 20) + " MiB free, " +
                      std::to_string((end - at) >> 20) + " MiB wanted)";
                return false;
            }
            a.extents.push_back({at, end - at});
            const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(end - at, a.contents.size() - at) : 0;
            if ((flat_ && cudaMemset(base + at, 0, (size_t) (end - at)) != cudaSuccess) ||
                (have > 0 && basalt::core::device_copy(base + at, a.contents.data() + at, (size_t) have, cudaMemcpyHostToDevice) != cudaSuccess)) {
                recount();
                err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            any = true;
        }
    }
    recount();
    // the zeroing is ordered before work on any stream that follows
    if (any && cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool KvArena::unmap(int64_t cells, std::string& err) {
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        // the cut: the start of the first mapping at or above `want`
        size_t keep = a.extents.size();
        while (keep > 0 && a.extents[keep - 1].off >= want) --keep;
        if (keep == a.extents.size()) continue;
        const uint64_t cut = a.extents[keep].off;
        if (!flat_) {
            a.range->trim(cut, reservoir_);   // waits for the device first
            if (const uint64_t left = a.range->backed(); left > cut) {
                // the device failed or the driver kept a mapping: the mappings still backed stay counted, the last one cut
                // to what is left of it
                while (!a.extents.empty() && a.extents.back().off >= left) a.extents.pop_back();
                if (!a.extents.empty()) a.extents.back().bytes = left - a.extents.back().off;
                recount();
                err = "the KV pools did not shrink: the device failed, or the driver refused to release a mapping";
                return false;
            }
        }
        a.extents.resize(keep);
    }
    recount();
    return true;
}

uint64_t KvArena::unmap_bytes(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        // the same walk as `unmap`: from the back, while a mapping starts at or above the cut
        for (auto it = a.extents.rbegin(); it != a.extents.rend() && it->off >= want; ++it) b += it->bytes;
    }
    return b;
}

}  // namespace basalt::core
