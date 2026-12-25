// include/basalt/core/elastic_array.hpp - a device array that reserves its whole address range up front and backs it with
// physical memory as it is used. The address never moves, so kernel arguments and captured graphs stay valid.
#pragma once

#include "basalt/core/kv_reservoir.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

class ElasticArray {
public:
    ElasticArray() = default;
    ~ElasticArray();
    ElasticArray(const ElasticArray&) = delete;
    ElasticArray& operator=(const ElasticArray&) = delete;

    /// Reserves `bytes` of address space; a grow maps whole steps of `step_granules` allocation granules. Without virtual
    /// memory management the whole array is allocated at once.
    bool open(uint64_t bytes, std::string& err, uint32_t step_granules = 4);
    /// Backs at least the first `bytes` bytes (rounded up to the allocation granularity; the new bytes are zeroed, on
    /// `stream`, which this waits for: null is the legacy stream, whose work queues behind whatever else runs on the card).
    /// False with `err` when the device has no memory for them with `keep_free` left; what was backed stays.
    /// With an active `reservoir` (a held KV floor) the new bytes are backed by its pages, one granule each: the floor's free
    /// pages first (no device memory is asked for), new ones above it (those need `keep_free` left free). An array that
    /// has backing keeps the source of its first bytes (the reservoir, or its own mappings) until a trim leaves it none.
    bool ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream = nullptr, KvReservoir* reservoir = nullptr);
    /// The device bytes ensure(bytes) would back beyond what is backed now (its rounding included); 0 when it backs nothing.
    uint64_t growth(uint64_t bytes) const;
    /// The device bytes ensure(bytes) backs from nothing (its rounding included), whatever is backed now; 0 for a plain
    /// array, which is backed whole from open.
    uint64_t span(uint64_t bytes) const;
    /// Gives back the whole allocations that lie past `bytes` (the device is synchronised first); the address range stays.
    /// Nothing is released when the device cannot be confirmed idle or the array's backing is uncertain.
    /// With an active `reservoir` the pages go back to it (the floor first, the driver above it).
    void trim(uint64_t bytes, KvReservoir* reservoir = nullptr);
    /// False once a new extent's map, clear or release could not be confirmed: the array is not grown or trimmed again.
    bool usable() const { return !unusable_; }
    /// The last ensure failed only because the device lacked the memory (nothing was mapped).
    bool out_of_memory() const { return out_of_memory_; }
    uint8_t* data() const { return base_; }
    uint64_t backed() const { return backed_; }
    /// Physical VRAM owned by this array (excludes zero-copy read-only aliases mapped from another ElasticArray).
    uint64_t owned_backed() const;
    /// Byte prefix currently mapped read-only as shared extents.
    uint64_t shared_bytes() const { return shared_bytes_; }
    bool has_shared() const { return shared_bytes_ > 0; }
    /// Zero-copy map immutable extents of `src` strictly below `limit_bytes` as read-only VMM aliases into this array.
    /// Returns total bytes mapped zero-copy (always a multiple of gran_ and <= limit_bytes).
    uint64_t share_prefix_from(ElasticArray& src, uint64_t limit_bytes, std::string& err);
    /// Ensures bytes at or above `cut_bytes` are writable private mappings (unmaps/CoWs any shared read-only extents
    /// overlapping [cut_bytes, shared_bytes_)). O(1) no-op when cut_bytes >= shared_bytes_.
    bool unshare_from(uint64_t cut_bytes, std::string& err, KvReservoir* reservoir = nullptr);
    /// Current extent offsets/sizes (for mirroring in KvArena).
    std::vector<std::pair<uint64_t, uint64_t>> extent_spans() const;
    uint64_t capacity() const { return reserved_; }
    /// The array is one whole allocation (no virtual memory management): backed and zeroed from open, never trimmed.
    bool plain() const { return plain_; }

    /// Shared ownership of a physical VMM allocation handle aliased RO across multiple ElasticArrays.
    struct SharedHandle {
        unsigned long long handle = 0;
        KvReservoir* reservoir = nullptr;
        int device = -1;
        ~SharedHandle();
    };
    /// One pinned RO VMM extent that can outlive the source slot and be re-attached to any target slot.
    struct PinnedExtent {
        uint64_t off = 0;
        uint64_t bytes = 0;
        unsigned long long handle = 0;
        std::shared_ptr<SharedHandle> shared;
    };
    /// Pins whole prefix extents within `[0, limit_bytes)` read-only on this array and returns their ref-counted
    /// handles in `out`. Returns the pinned byte length (0 if unsupported or no whole extent fits).
    uint64_t pin_prefix(uint64_t limit_bytes, std::vector<PinnedExtent>& out, std::string& err);
    /// Unmaps this array and attaches `pinned` extents read-only in one batched `set_access` call.
    uint64_t attach_pinned(const std::vector<PinnedExtent>& pinned, KvReservoir* reservoir, std::string& err);

private:
    bool ensure_paged(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir& reservoir);
    struct Extent {
        uint64_t off = 0, bytes = 0;
        unsigned long long handle = 0;
        std::shared_ptr<SharedHandle> shared;
        bool is_alias = false;
    };
    uint8_t* base_ = nullptr;
    uint64_t reserved_ = 0, backed_ = 0, gran_ = 0, step_ = 0, shared_bytes_ = 0;
    int device_ = -1;
    bool unusable_ = false;   // a map, clear or release could not be confirmed: the range's backing is not known
    bool out_of_memory_ = false;
    bool plain_ = false;   // one cudaMalloc, no virtual memory
    std::vector<Extent> extents_;
    KvReservoir* reservoir_ = nullptr;   // the source of extents_' pages (one granule each); null: its own mappings
};

}  // namespace basalt::core
