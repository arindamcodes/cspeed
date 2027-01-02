// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>

namespace basalt::core {

namespace {
// The new bytes are zero before any other stream can read them.
bool clear_extent(void* data, uint64_t bytes, bool& idle, cudaStream_t stream = nullptr) {
    const cudaError_t clear = cudaMemsetAsync(data, 0, bytes, stream);
    idle = cudaStreamSynchronize(stream) == cudaSuccess;
    return clear == cudaSuccess && idle;
}
}  // namespace

ElasticArray::SharedHandle::~SharedHandle() {
    if (!handle) return;
    const OnDevice on_device(device);
    if (reservoir) reservoir->give(handle);
    else (void) vmm::release(handle);
}

ElasticArray::~ElasticArray() {
    if (!base_) return;
    const OnDevice on_device(device_);
    if (plain_) {
        cudaFree(base_);
        return;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return;
    for (Extent& e : extents_) {
        if (e.shared) {
            (void) vmm::unmap_only(base_ + e.off, e.bytes);
            e.shared.reset();
        } else if (reservoir_) {
            if (vmm::unmap_only(base_ + e.off, e.bytes)) reservoir_->give(e.handle);
        } else {
            vmm::unmap(base_ + e.off, e.bytes, e.handle);
        }
    }
    vmm::release_range(base_, reserved_);
}

uint64_t ElasticArray::owned_backed() const {
    if (plain_) return backed_;
    uint64_t b = 0;
    for (const Extent& e : extents_)
        if (!e.is_alias) b += e.bytes;
    return b;
}

std::vector<std::pair<uint64_t, uint64_t>> ElasticArray::extent_spans() const {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    out.reserve(extents_.size());
    for (const Extent& e : extents_) out.emplace_back(e.off, e.bytes);
    return out;
}

uint64_t ElasticArray::pin_prefix(uint64_t limit_bytes, std::vector<PinnedExtent>& out, std::string& err) {
    out.clear();
    if (unusable_ || plain_ || !base_ || limit_bytes == 0 || extents_.empty()) return 0;
    const OnDevice on_device(device_);
    uint64_t pinned_end = 0;
    uint64_t ro_begin = UINT64_MAX, ro_end = 0;
    for (Extent& se : extents_) {
        if (se.off != pinned_end) break;
        if (se.off + se.bytes > limit_bytes) break;
        if (!se.shared) {
            if (ro_begin == UINT64_MAX) ro_begin = se.off;
            ro_end = se.off + se.bytes;
            auto sh = std::make_shared<SharedHandle>();
            sh->handle = se.handle;
            sh->reservoir = reservoir_;
            sh->device = device_;
            se.shared = std::move(sh);
            if (se.off + se.bytes > shared_bytes_) shared_bytes_ = se.off + se.bytes;
        }
        out.push_back(PinnedExtent{se.off, se.bytes, se.handle, se.shared});
        pinned_end = se.off + se.bytes;
    }
    if (ro_begin < ro_end && !vmm::set_access(base_ + ro_begin, ro_end - ro_begin, /*writable=*/false)) {
        err = "VMM batched set_access(RO) failed during pin_prefix";
        out.clear();
        return 0;
    }
    return pinned_end;
}

uint64_t ElasticArray::attach_pinned(const std::vector<PinnedExtent>& pinned, KvReservoir* reservoir, std::string& err) {
    if (unusable_ || plain_ || !base_ || pinned.empty()) return 0;
    const OnDevice on_device(device_);
    // Fast path: if this slot already maps the exact same immutable RO SharedHandles at offset 0, skip
    // unmapping & remapping them (0 VMM syscalls). Keep at most one private writable boundary extent above
    // the shared prefix and zero it on-device so copy_pinned_tail / slot_kv_back incur zero page churn
    // while guaranteeing zero cross-user data leakage.
    uint64_t expected_end = 0;
    bool already_mapped = extents_.size() >= pinned.size();
    for (size_t i = 0; i < pinned.size(); ++i) {
        const PinnedExtent& pe = pinned[i];
        if (pe.off != expected_end || pe.off + pe.bytes > reserved_ || !pe.shared) {
            already_mapped = false;
            break;
        }
        expected_end = pe.off + pe.bytes;
        if (already_mapped) {
            const Extent& ex = extents_[i];
            if (ex.off != pe.off || ex.bytes != pe.bytes || ex.handle != pe.handle ||
                ex.shared.get() != pe.shared.get()) {
                already_mapped = false;
            }
        }
    }
    if (already_mapped && expected_end > 0 && shared_bytes_ >= expected_end) {
        if (extents_.size() > pinned.size()) {
            const Extent& tail = extents_[pinned.size()];
            if (!tail.is_alias && !tail.shared && tail.off == expected_end) {
                const uint64_t keep_end = tail.off + tail.bytes;
                if (backed_ > keep_end) trim(keep_end);
                if (!unusable_ && backed_ >= keep_end) {
                    if (cudaMemsetAsync(base_ + expected_end, 0, (size_t) (keep_end - expected_end)) != cudaSuccess) {
                        err = "cudaMemsetAsync failed on reused boundary extent during attach_pinned";
                        unusable_ = true;
                        return 0;
                    }
                }
            } else {
                trim(expected_end);
            }
        }
        if (unusable_) return 0;
        shared_bytes_ = expected_end;
        reservoir_ = pinned.front().shared->reservoir ? pinned.front().shared->reservoir : reservoir;
        return expected_end;
    }
    trim(0);
    if (unusable_ || backed_ != 0) return 0;
    uint64_t shared_end = 0;
    for (const PinnedExtent& pe : pinned) {
        if (pe.off != shared_end || pe.off + pe.bytes > reserved_ || !pe.shared) break;
        if (!vmm::map_handle_raw(base_ + pe.off, pe.bytes, pe.handle)) {
            err = "VMM map_handle_raw failed during attach_pinned";
            break;
        }
        extents_.push_back(Extent{pe.off, pe.bytes, pe.handle, pe.shared, /*is_alias=*/true});
        shared_end = pe.off + pe.bytes;
    }
    if (shared_end > 0 && !vmm::set_access(base_, shared_end, /*writable=*/false)) {
        err = "VMM batched set_access(RO) failed during attach_pinned";
        (void) vmm::unmap_only(base_, shared_end);
        for (Extent& e : extents_) e.shared.reset();
        extents_.clear();
        shared_end = 0;
    }
    backed_ = shared_end;
    shared_bytes_ = shared_end;
    if (shared_end > 0) reservoir_ = pinned.front().shared->reservoir ? pinned.front().shared->reservoir : reservoir;
    return shared_end;
}

uint64_t ElasticArray::share_prefix_from(ElasticArray& src, uint64_t limit_bytes, std::string& err) {
    if (unusable_ || plain_ || !base_ || src.unusable_ || src.plain_ || !src.base_ || src.device_ != device_ ||
        limit_bytes == 0 || src.extents_.empty())
        return 0;
    const OnDevice on_device(device_);
    trim(0);
    if (unusable_ || backed_ != 0) return 0;
    uint64_t shared_end = 0;
    uint64_t src_ro_begin = UINT64_MAX, src_ro_end = 0;
    for (Extent& se : src.extents_) {
        if (se.off != shared_end) break;
        if (se.off + se.bytes > limit_bytes || se.off + se.bytes > reserved_) break;
        if (!vmm::map_handle_raw(base_ + se.off, se.bytes, se.handle)) {
            err = "VMM map_handle_raw failed on shared prefix extent";
            break;
        }
        if (!se.shared) {
            if (src_ro_begin == UINT64_MAX) src_ro_begin = se.off;
            src_ro_end = se.off + se.bytes;
            auto sh = std::make_shared<SharedHandle>();
            sh->handle = se.handle;
            sh->reservoir = src.reservoir_;
            sh->device = src.device_;
            se.shared = std::move(sh);
            if (se.off + se.bytes > src.shared_bytes_) src.shared_bytes_ = se.off + se.bytes;
        }
        extents_.push_back(Extent{se.off, se.bytes, se.handle, se.shared, /*is_alias=*/true});
        shared_end = se.off + se.bytes;
    }
    if (src_ro_begin < src_ro_end && !vmm::set_access(src.base_ + src_ro_begin, src_ro_end - src_ro_begin, /*writable=*/false)) {
        err = "VMM batched set_access(RO) failed on source prefix";
    }
    if (shared_end > 0 && !vmm::set_access(base_, shared_end, /*writable=*/false)) {
        err = "VMM batched set_access(RO) failed on shared prefix";
        for (Extent& e : extents_) {
            (void) vmm::unmap_only(base_ + e.off, e.bytes);
            e.shared.reset();
        }
        extents_.clear();
        shared_end = 0;
    }
    backed_ = shared_end;
    shared_bytes_ = shared_end;
    if (shared_end > 0) reservoir_ = src.reservoir_;
    return shared_end;
}

bool ElasticArray::unshare_from(uint64_t cut_bytes, std::string& err, KvReservoir* reservoir) {
    if (unusable_ || plain_ || shared_bytes_ == 0 || cut_bytes >= shared_bytes_) return true;
    const OnDevice on_device(device_);
    if (cut_bytes == 0) {
        trim(0, reservoir);
        return !unusable_;
    }
    // Find first extent overlapping [cut_bytes, shared_bytes_).
    size_t first = extents_.size();
    for (size_t i = 0; i < extents_.size(); ++i) {
        if (extents_[i].off + extents_[i].bytes > cut_bytes) {
            first = i;
            break;
        }
    }
    if (first == extents_.size()) return true;
    const uint64_t keep_off = extents_[first].off;
    const uint64_t copy_len = cut_bytes > keep_off ? cut_bytes - keep_off : 0;
    void* tmp = nullptr;
    if (copy_len > 0) {
        if (cudaDeviceSynchronize() != cudaSuccess || cudaMalloc(&tmp, (size_t) copy_len) != cudaSuccess ||
            cudaMemcpy(tmp, base_ + keep_off, (size_t) copy_len, cudaMemcpyDeviceToDevice) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            if (tmp) cudaFree(tmp);
            err = "VMM CoW snapshot failed during unshare_from";
            return false;
        }
    }
    trim(keep_off, reservoir);
    if (unusable_) {
        if (tmp) cudaFree(tmp);
        err = "VMM trim failed during unshare_from";
        return false;
    }
    if (copy_len > 0) {
        const bool ok = ensure(cut_bytes, 0, err, nullptr, reservoir ? reservoir : reservoir_) &&
                        cudaMemcpy(base_ + keep_off, tmp, (size_t) copy_len, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                        cudaDeviceSynchronize() == cudaSuccess;
        cudaFree(tmp);
        if (!ok) {
            if (err.empty()) err = "VMM CoW restore failed during unshare_from";
            return false;
        }
    }
    return true;
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules) {
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    if (vmm::supported()) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        const uint64_t g = vmm::granularity();
        if (g > 0 && bytes <= kMax - (g - 1)) {
            const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
            const uint64_t step = g <= kMax / mult ? g * mult : g;
            const uint64_t res = (bytes + g - 1) / g * g;
            if (uint8_t* va = vmm::reserve(res); va != nullptr) {
                device_ = dev;
                gran_ = g;
                step_ = step;
                reserved_ = res;
                base_ = va;
                return true;
            }
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, (size_t) bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory for the array";
        return false;
    }
    bool idle = false;
    if (!clear_extent(p, bytes, idle)) {
        if (idle) cudaFree(p);
        (void) cudaGetLastError();
        err = "cannot initialize the array";
        return false;
    }
    device_ = dev;
    base_ = (uint8_t*) p;
    reserved_ = backed_ = bytes;
    plain_ = true;
    return true;
}

uint64_t ElasticArray::span(uint64_t bytes) const {
    if (!base_ || plain_ || gran_ == 0 || step_ == 0 || bytes == 0 || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (step_ - 1) ? (bytes + step_ - 1) / step_ * step_ : reserved_;
    return std::min(reserved_, rounded);
}

uint64_t ElasticArray::growth(uint64_t bytes) const {
    if (bytes <= backed_) return 0;
    const uint64_t target = span(bytes);
    return target > backed_ ? target - backed_ : 0;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream, KvReservoir* reservoir) {
    out_of_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (bytes <= backed_) return true;
    if (bytes > reserved_) {
        err = "the array is full";
        return false;
    }
    const uint64_t n = growth(bytes);
    if (n == 0) return true;
    const OnDevice on_device(device_);
    const uint64_t want = backed_ + n;
    // the first extent decides where the array's pages come from until it holds none again: its extents are all the
    // reservoir's one-granule pages or all its own mappings
    if (extents_.empty()) reservoir_ = reservoir != nullptr && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr;
    if (reservoir_) return ensure_paged(n, keep_free, err, stream, *reservoir_);
    if (keep_free > 0) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!device_memory(-1, free_b, total_b, why)) {
            err = "cannot read the free device memory: " + why;
            return false;
        }
        if (keep_free > free_b || n > free_b - keep_free) {
            err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
            return false;
        }
    }
    const unsigned long long h = vmm::map(base_ + backed_, n, &out_of_memory_);
    if (!h) {   // any failure but a clean out-of-memory may leave the range mapped untracked
        unusable_ = !out_of_memory_;
        err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be mapped";
        return false;
    }
    bool idle = false;
    if (!clear_extent(base_ + backed_, n, idle, (cudaStream_t) stream)) {
        if (!idle) extents_.push_back(Extent{backed_, n, h, {}, false});
        unusable_ = !idle || !vmm::unmap(base_ + backed_, n, h);
        err = "cannot initialize the array's new backing";
        return false;
    }
    extents_.push_back(Extent{backed_, n, h, {}, false});
    backed_ = want;
    return true;
}

bool ElasticArray::ensure_paged(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir& res) {
    const uint64_t pages = n / gran_;
    if (keep_free > 0) {   // only the pages the floor cannot give are new device memory
        const uint64_t fresh = pages > res.free_pages() ? (pages - res.free_pages()) * gran_ : 0;
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (fresh > 0) {
            if (!device_memory(-1, free_b, total_b, why)) {
                err = "cannot read the free device memory: " + why;
                return false;
            }
            if (keep_free > free_b || fresh > free_b - keep_free) {
                err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
                return false;
            }
        }
    }
    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {   // the pages mapped so far go back; the extents past `first` are this call's
        while (extents_.size() > first) {
            const Extent& e = extents_.back();
            if (!vmm::unmap_only(base_ + e.off, e.bytes)) {   // still mapped: its record stays and its page is not given back
                unusable_ = true;
                return;
            }
            res.give(e.handle);
            extents_.pop_back();
        }
    };
    for (uint64_t i = 0; i < pages; ++i) {
        const unsigned long long h = res.take(&out_of_memory_);
        if (!h) {
            undo();
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be created";
            return false;
        }
        if (!vmm::map_handle_raw(base_ + start + i * gran_, gran_, h)) {
            res.give(h);
            undo();
            unusable_ = true;   // a failed map may leave the range in an unknown state
            err = "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back(Extent{start + i * gran_, gran_, h, {}, false});
    }
    if (n > 0 && !vmm::set_access(base_ + start, n, /*writable=*/true)) {
        undo();
        unusable_ = true;
        err = "the array's new backing could not be made writable";
        return false;
    }
    bool idle = false;
    if (!clear_extent(base_ + start, n, idle, (cudaStream_t) stream)) {
        if (!idle) unusable_ = true;   // work may still touch the pages: they stay mapped and recorded
        else undo();
        err = "cannot initialize the array's new backing";
        return false;
    }
    backed_ = start + n;
    return true;
}

void ElasticArray::trim(uint64_t bytes, KvReservoir*) {
    if (unusable_ || plain_ || !base_ || extents_.empty() || extents_.back().off < bytes) return;
    const OnDevice on_device(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
        unusable_ = true;
        return;
    }
    // Find first extent with off >= bytes and verify the tail is contiguous so we can unmap the entire range
    // in a single cuMemUnmap syscall instead of O(N) per-2MiB driver calls.
    size_t keep = extents_.size();
    while (keep > 0 && extents_[keep - 1].off >= bytes) --keep;
    bool contiguous = keep < extents_.size();
    for (size_t i = keep + 1; contiguous && i < extents_.size(); ++i)
        if (extents_[i].off != extents_[i - 1].off + extents_[i - 1].bytes) contiguous = false;
    if (contiguous) {
        const uint64_t unmap_off = extents_[keep].off;
        const uint64_t unmap_end = extents_.back().off + extents_.back().bytes;
        if (!vmm::unmap_only(base_ + unmap_off, unmap_end - unmap_off)) {
            unusable_ = true;
            return;
        }
        for (size_t i = extents_.size(); i-- > keep;) {
            Extent& e = extents_[i];
            if (e.shared) e.shared.reset();
            else if (reservoir_) reservoir_->give(e.handle);
            else (void) vmm::release(e.handle);
        }
        extents_.resize(keep);
    } else {
        while (!extents_.empty() && extents_.back().off >= bytes) {
            Extent& e = extents_.back();
            if (e.shared) {
                if (!vmm::unmap_only(base_ + e.off, e.bytes)) {
                    unusable_ = true;
                    break;
                }
                e.shared.reset();
            } else {
                if (reservoir_ ? !vmm::unmap_only(base_ + e.off, e.bytes) : !vmm::unmap(base_ + e.off, e.bytes, e.handle)) {
                    unusable_ = true;
                    break;
                }
                if (reservoir_) reservoir_->give(e.handle);
            }
            extents_.pop_back();
        }
    }
    backed_ = std::min(backed_, extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes);
    shared_bytes_ = std::min(shared_bytes_, backed_);
}

}  // namespace basalt::core
