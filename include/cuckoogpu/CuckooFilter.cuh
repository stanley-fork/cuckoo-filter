#pragma once

#include <cooperative_groups.h>
#include <thrust/device_vector.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cub/cub.cuh>
#include <cuda/atomic>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <mutex>
#include <vector>
#include "bucket_policies.cuh"
#include "hashutil.cuh"
#include "helpers.cuh"

namespace cuckoogpu {

/**
 * @brief Eviction policy for the Cuckoo Filter.
 */
enum class EvictionPolicy {
    BFS,  ///< Breadth-first search (default)
    DFS   ///< Pure depth-first search
};

/**
 * @brief Configuration structure for the Cuckoo Filter.
 *
 * This struct defines the compile-time parameters for the Cuckoo Filter,
 * including key type, tag size, bucket size, and eviction policies.
 *
 * @tparam T The type of the keys stored in the filter.
 * @tparam bitsPerTag_ Number of bits per fingerprint tag.
 * @tparam maxEvictions_ Maximum number of evictions during insertion before failure.
 * @tparam blockSize_ CUDA block size for kernels.
 * @tparam bucketSize_ Number of slots per bucket.
 * @tparam AltBucketPolicy_ Policy for calculating alternate bucket indices.
 * @tparam evictionPolicy_ Policy for eviction during insertion (DFS or BFS).
 * @tparam WordType_ The atomic word type for bucket storage (uint32_t or uint64_t).
 */
template <
    typename T,
    size_t bitsPerTag_,
    size_t maxEvictions_ = 500,
    size_t blockSize_ = 256,
    size_t bucketSize_ = 16,
    template <typename, typename, size_t, size_t> class AltBucketPolicy_ = XorAltBucketPolicy,
    EvictionPolicy evictionPolicy_ = EvictionPolicy::BFS,
    typename WordType_ = uint64_t>
struct Config {
    using KeyType = T;
    static constexpr size_t bitsPerTag = bitsPerTag_;
    static constexpr size_t maxEvictions = maxEvictions_;
    static constexpr size_t blockSize = blockSize_;
    static constexpr size_t bucketSize = bucketSize_;
    static constexpr EvictionPolicy evictionPolicy = evictionPolicy_;

    using TagType = typename std::conditional<
        bitsPerTag <= 8,
        uint8_t,
        typename std::conditional<bitsPerTag <= 16, uint16_t, uint32_t>::type>::type;

    using WordType = WordType_;
    static_assert(
        std::is_same_v<WordType, uint32_t> || std::is_same_v<WordType, uint64_t>,
        "WordType must be uint32_t or uint64_t"
    );
    static_assert(sizeof(TagType) <= sizeof(WordType), "TagType must fit within WordType");

    /// The top bit of every slot holds the bucket's overflow mask, so fingerprints use the rest.
    using AltBucketPolicy = AltBucketPolicy_<KeyType, TagType, bitsPerTag - 1, bucketSize_>;
};

template <typename Config>
class Filter;

namespace detail {

/**
 * @brief Kernel for inserting keys into the filter.
 */
template <typename Config>
__global__ void insertKernel(
    const typename Config::KeyType* keys,
    bool* output,
    size_t n,
    Filter<Config>* filter,
    uint32_t* evictionAttempts
);

/**
 * @brief Kernel for inserting pre-sorted keys into the filter.
 */
template <typename Config>
__global__ void insertKernelSorted(
    const typename Filter<Config>::PackedTagType* packedTags,
    bool* output,
    size_t n,
    Filter<Config>* filter,
    uint32_t* evictionAttempts
);

/**
 * @brief Kernel for computing packed tags for sorting.
 */
template <typename Config>
__global__ void computePackedTagsKernel(
    const typename Config::KeyType* keys,
    typename Filter<Config>::PackedTagType* packedTags,
    size_t n,
    size_t numBuckets
);

/**
 * @brief Kernel for checking existence of keys.
 */
template <typename Config>
__global__ void containsKernel(
    const typename Config::KeyType* keys,
    bool* output,
    size_t n,
    Filter<Config>* filter
);

/**
 * @brief Kernel for deleting keys.
 */
template <typename Config>
__global__ void
deleteKernel(const typename Config::KeyType* keys, bool* output, size_t n, Filter<Config>* filter);

/// Keys handled per thread by the region scatter kernel. Larger tiles mean shorter per-tile run
/// tables for the gather; sixteen keys still leave enough loads in flight at three blocks per SM.
inline constexpr size_t partitionItemsPerThread = 16;

/// Keys handled per thread by `gatherBitmapKernel`, whose blocks each cover one scatter tile.
inline constexpr size_t gatherItemsPerThread = 8;

/// Upper bound on the number of regions a batch is split into (sizes shared memory).
inline constexpr uint32_t maxRegions = 1024;

/// Threads per block of `regionSortedKernel`; also its number of local-bucket bins.
inline constexpr uint32_t sortedThreads = 512;

/// Resident `regionSortedKernel` blocks per SM. Two blocks let one block's DRAM-bound tag load
/// and sort overlap the other's L2-bound bucket visits; more would spill registers.
inline constexpr uint32_t sortedBlocksPerSm = 2;

/// What `regionSortedKernel` does with each entry of a region-grouped batch.
enum class RegionOp {
    Contains,
    Insert,
    Delete
};

/**
 * Region-grouped batch entries one `regionSortedKernel` block sorts and visits: 80 bytes of
 * entries per thread, the most for which two blocks' chunks still fit in an SM's shared memory.
 * Larger chunks are denser, so a warp's sorted entries touch fewer cache lines.
 */
template <typename RegionTagType>
inline constexpr uint32_t sortedChunk = sortedThreads * (80 / sizeof(RegionTagType));

/// Dynamic shared memory of `regionSortedKernel`: the sorted chunk plus its result bitmap.
template <typename RegionTagType>
inline constexpr size_t sortedSharedBytes =
    sortedChunk<RegionTagType> * sizeof(RegionTagType) + sortedChunk<RegionTagType> / 8;

/**
 * @brief Layout of a region-grouped batch: region r owns slots [r * capacity, (r + 1) * capacity)
 * and covers the buckets whose index has r as its top bits.
 */
struct RegionLayout {
    uint32_t localBits;   ///< Bucket-index bits below the region index
    uint32_t numRegions;  ///< Number of regions (power of two)
    uint32_t capacity;    ///< Slots per region
};

/**
 * @brief Where a region-grouped batch put each input key, in 16 bits per key instead of a 32-bit
 * slot. The scatter kernel claims, for each tile of keys and each region, a run of consecutive
 * slots starting at runSlot[t * numRegions + b]. Key i's code keyRun[i] holds its region b in
 * the top log2(numRegions) bits and its rank within the run in the rest, so it lands in slot
 * runSlot[...] + rank. A run too long for its rank bits counts as a region overflow.
 */
struct KeyPlacement {
    uint16_t* keyRun;   ///< Per key: region (high bits) and rank within its tile's run (low bits)
    uint32_t* runSlot;  ///< Per tile and region: slot of the run's first key
};

/// Bits of a `KeyPlacement` code that hold the rank within a run.
__device__ inline uint32_t runRankBits(uint32_t numRegions) {
    return 16 - (31 - __clz(numRegions));
}

/**
 * @brief Hashes keys and scatters region-local tags into their region's slots. Sets *overflow if
 * any region runs out of capacity. Fills `placement` unless its pointers are null.
 */
template <typename Config, bool HighBins = false>
__global__ void regionScatterKernel(
    const typename Config::KeyType* keys,
    size_t n,
    size_t numBuckets,
    RegionLayout layout,
    uint32_t* regionCounts,
    typename Filter<Config>::RegionTagType* tags,
    KeyPlacement placement,
    uint32_t* overflow
);

/**
 * @brief Applies `Op` to every occupied slot of a region-grouped batch, one chunk of a region per
 * block. If `results` is non-null, writes a bitmap with one bit per slot. Mutations update the
 * occupancy counter.
 */
template <typename Config, RegionOp Op>
__global__ void regionSortedKernel(
    const typename Filter<Config>::RegionTagType* tags,
    const uint32_t* regionCounts,
    RegionLayout layout,
    uint32_t* results,
    Filter<Config>* filter
);

/**
 * @brief output[i] = the `results` bit of the slot key i was scattered to, one scatter tile per
 * block.
 */
template <typename Config>
__global__ void gatherBitmapKernel(
    const uint32_t* results,
    KeyPlacement placement,
    uint32_t numRegions,
    const uint32_t* overflow,
    bool* output,
    size_t n
);

/// Keys per block in `subScatterStagedKernel`: 1024 keys (4/thread) uses ~5.5 KiB SMEM so
/// 2 blocks/SM (512 threads + 11 KiB SMEM) backfill the idle resources alongside shardSmemKernel.
inline constexpr uint32_t subScatterTileSize = 1024;

/// Threads per block of `shardSmemKernel`. 1024 threads/block gives 67% occupancy (32 warps/SM)
/// even when a 64–90 KiB shard limits residency to one block per SM.
inline constexpr uint32_t shardThreads = 1024;

/// Maximum keys per SMEM insert wave inside one 64 KiB shard (< 65535 so packed 16-bit
/// per-bucket counters can never overflow across halves during Phase 1/2 atomicAdd).
inline constexpr uint32_t shardMaxWaveKeys = 32768;

/// Maximum entries buffered in the per-shard SMEM eviction queue before chunked fallback.
inline constexpr uint32_t shardMaxEvictQueue = 2048;

/// Dynamic shared memory bytes needed by `shardSmemKernel` for any 64 KiB shard config.
template <typename Config, RegionOp Op>
inline constexpr size_t shardSmemBytes = []() -> size_t {
    if constexpr (Op != RegionOp::Insert || !Config::AltBucketPolicy::supportsSmemShards) {
        return 65536;
    } else {
        constexpr size_t shardBuckets = Config::AltBucketPolicy::localShardBuckets;
        constexpr size_t shardSlots = shardBuckets * Config::bucketSize;
        constexpr size_t slotCountBytes =
            shardBuckets <= 2048 ? shardBuckets * sizeof(uint32_t)
                                 : ((shardBuckets + 1) / 2) * sizeof(uint32_t);
        constexpr size_t overflowBytes = ((shardSlots + 31) / 32) * sizeof(uint32_t);
        constexpr size_t placedBytes = (shardMaxWaveKeys / 32) * sizeof(uint32_t);
        constexpr size_t evictQueueBytes = shardMaxEvictQueue * sizeof(uint16_t);
        return 65536 + slotCountBytes + overflowBytes + placedBytes + evictQueueBytes;
    }
}();

template <typename Config, uint32_t NumShards, uint32_t Threads, uint32_t TileKeys>
__global__ void directShardScatterKernel(
    const typename Config::KeyType* keys,
    size_t n,
    size_t numBuckets,
    uint32_t shardBits,
    uint32_t shardCap,
    uint32_t* shardCounts,
    typename Filter<Config>::RegionTagType* shardTags,
    uint32_t* overflow
);

template <typename Config, bool WithResults>
__global__ void subScatterStagedKernel(
    const typename Filter<Config>::RegionTagType* tags,
    const uint32_t* regionCounts,
    RegionLayout layout,
    uint32_t rStart,
    uint32_t tilesPerRegion,
    uint32_t numSub,
    uint32_t shardBits,
    uint32_t shardCap,
    uint32_t regionSubCap,
    typename Filter<Config>::RegionTagType* subTags,
    uint16_t* subKeyRun,
    uint32_t* subRunSlot,
    uint32_t* shardCounts,
    uint32_t* overflow
);

template <typename Config, RegionOp Op>
__global__ void shardSmemKernel(
    const typename Filter<Config>::RegionTagType* subTags,
    const uint32_t* regionCounts,
    RegionLayout layout,
    uint32_t rStart,
    uint32_t numSub,
    uint32_t subBits,
    uint32_t shardBits,
    uint32_t shardCap,
    uint32_t regionSubCap,
    const uint32_t* shardCounts,
    uint32_t* subResults,
    bool filterEmpty,
    Filter<Config>* filter
);

template <typename Config>
__global__ void subGatherKernel(
    const uint16_t* subKeyRun,
    const uint32_t* subRunSlot,
    const uint32_t* subResults,
    const uint32_t* regionCounts,
    RegionLayout layout,
    uint32_t rStart,
    uint32_t tilesPerRegion,
    uint32_t numSub,
    uint32_t regionSubCap,
    uint32_t* results
);

}  // namespace detail

/**
 * @brief A CUDA-accelerated Cuckoo Filter implementation.
 *
 * This class implements a Cuckoo Filter using CUDA for high-throughput
 * insertion, lookup, and deletion. It supports concurrent operations
 * and uses atomic operations for thread safety within buckets.
 *
 * @tparam Config The configuration structure defining filter parameters.
 */
template <typename Config>
struct Filter {
    using T = typename Config::KeyType;
    static constexpr size_t bitsPerTag = Config::bitsPerTag;

    using TagType = typename Config::TagType;
    using AltBucketPolicy = typename Config::AltBucketPolicy;

    static constexpr size_t tagEntryBytes = sizeof(TagType);
    static constexpr size_t bucketSize = Config::bucketSize;

    static constexpr size_t maxEvictions = Config::maxEvictions;
    static constexpr size_t blockSize = Config::blockSize;
    static_assert(
        bitsPerTag == 8 || bitsPerTag == 16 || bitsPerTag == 32,
        "The tag must be 8, 16 or 32 bits"
    );

    static_assert(detail::powerOfTwo(bucketSize), "Bucket size must be a power of 2");

    using PackedTagType = typename std::conditional<bitsPerTag <= 8, uint32_t, uint64_t>::type;

    /// Region-local tag: the primary bucket's index bits below its region, then the fingerprint.
    using RegionTagType = std::conditional_t<bitsPerTag <= 16, uint32_t, uint64_t>;

    /**
     * @brief This is used by the sorted insert kernel to store the fingerprint and primary bucket
     * index in a compact format that allows you to sort them directly since the bucket index lives
     * in the upper bits.
     *
     */
    struct PackedTag {
        PackedTagType value;

        // Lower bits = fingerprint
        // Upper bits = bucket index
        static constexpr size_t fpBits = bitsPerTag;
        static constexpr size_t totalBits = sizeof(PackedTagType) * 8;
        static constexpr size_t bucketIdxBits = totalBits - fpBits;

        static_assert(fpBits < totalBits, "fpBits must leave at least some bits for bucketIdx");

        static constexpr PackedTagType fpMask = PackedTagType((1ULL << fpBits) - 1ULL);

        static constexpr PackedTagType bucketIdxMask =
            PackedTagType(((1ULL << bucketIdxBits) - 1ULL) << fpBits);

        __host__ __device__ PackedTag() : value(0) {
        }

        __host__ __device__ PackedTag(TagType fp, uint64_t bucketIdx) : value(0) {
            setFingerprint(fp);
            setBucketIdx(bucketIdx);
        }

        __host__ __device__ TagType getFingerprint() const {
            return static_cast<TagType>(value & fpMask);
        }

        __host__ __device__ uint64_t getBucketIndex() const {
            return uint64_t((value & bucketIdxMask) >> fpBits);
        }

        __host__ __device__ void setFingerprint(TagType fp) {
            value = (value & ~fpMask) | (static_cast<PackedTagType>(fp) & fpMask);
        }

        __host__ __device__ void setBucketIdx(size_t bucketIdx) {
            PackedTagType v = static_cast<PackedTagType>(bucketIdx) << fpBits;
            value = (value & ~bucketIdxMask) | v;
        }
    };

    static constexpr TagType EMPTY = 0;
    /// Fingerprint bits of a slot. The top bit of every slot instead belongs to its bucket's
    /// overflow mask (see `Bucket::overflowBit`).
    static constexpr size_t fpMask = (1ULL << (bitsPerTag - 1)) - 1;

    /**
     * @brief Bucket structure that holds the fingerprint and tags for a given bucket.
     * The bucket is divided into words, where each word contains one or more fingerprints
     * depending on tag size.
     *
     * This optimisation allows us to avoid having to perform atomic operations on every fingerprint
     * in the bucket, the extra computational overhead is negligible.
     *
     * For efficiency reasons, the number of fingerprints per word is enforced to be a power of 2,
     * same goes for the total number of fingerprints in the bucket.
     *
     */
    struct Bucket {
        static_assert(detail::powerOfTwo(bitsPerTag), "bitsPerTag must be a power of 2");

        using WordType = typename Config::WordType;

        static constexpr size_t tagsPerWord = sizeof(WordType) / sizeof(TagType);
        static_assert(tagsPerWord >= 1, "TagType must fit within WordType");
        static_assert(bucketSize % tagsPerWord == 0, "bucketSize must be divisible by tagsPerWord");
        static_assert(detail::powerOfTwo(tagsPerWord), "tagsPerWord must be a power of 2");

        static constexpr size_t wordCount = bucketSize / tagsPerWord;
        static_assert(detail::powerOfTwo(wordCount), "wordCount must be a power of 2");

        cuda::std::atomic<WordType> packedTags[wordCount];

        /**
         * @brief Relaxed, device-scope atomic view of one bucket word.
         *
         * The filter is only mutated by kernels on its own device, so system scope is not needed.
         * Raw intrinsics keep `expected` in registers; libcu++ atomics spill it to local memory.
         */
        struct WordRef {
            WordType* ptr;

            __device__ __forceinline__ WordType load(cuda::memory_order) const {
                WordType v;
                if constexpr (sizeof(WordType) == 8) {
                    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(ptr));
                } else {
                    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
                }
                return v;
            }

            __device__ __forceinline__ bool compare_exchange_strong(
                WordType& expected,
                WordType desired,
                cuda::memory_order,
                cuda::memory_order
            ) const {
                WordType old;
                if constexpr (sizeof(WordType) == 8) {
                    asm volatile("atom.relaxed.gpu.global.cas.b64 %0, [%1], %2, %3;"
                                 : "=l"(old)
                                 : "l"(ptr), "l"(expected), "l"(desired)
                                 : "memory");
                } else {
                    asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;"
                                 : "=r"(old)
                                 : "l"(ptr), "r"(expected), "r"(desired)
                                 : "memory");
                }
                const bool success = old == expected;
                expected = old;
                return success;
            }

            __device__ __forceinline__ bool compare_exchange_weak(
                WordType& expected,
                WordType desired,
                cuda::memory_order success,
                cuda::memory_order failure
            ) const {
                return compare_exchange_strong(expected, desired, success, failure);
            }

            __device__ __forceinline__ void fetchOr(WordType bits) const {
                if constexpr (sizeof(WordType) == 8) {
                    asm volatile("red.relaxed.gpu.global.or.b64 [%0], %1;"
                                 :
                                 : "l"(ptr), "l"(bits)
                                 : "memory");
                } else {
                    asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;"
                                 :
                                 : "l"(ptr), "r"(bits)
                                 : "memory");
                }
            }

            __device__ __forceinline__ WordType fetchAnd(WordType mask) const {
                WordType old;
                if constexpr (sizeof(WordType) == 8) {
                    asm volatile("atom.relaxed.gpu.global.and.b64 %0, [%1], %2;"
                                 : "=l"(old)
                                 : "l"(ptr), "l"(mask)
                                 : "memory");
                } else {
                    asm volatile("atom.relaxed.gpu.global.and.b32 %0, [%1], %2;"
                                 : "=r"(old)
                                 : "l"(ptr), "r"(mask)
                                 : "memory");
                }
                return old;
            }
        };

        __device__ __forceinline__ WordRef word(size_t idx) {
            return {reinterpret_cast<WordType*>(&packedTags[idx])};
        }

        __host__ __device__ __forceinline__ TagType
        extractTag(WordType packed, size_t tagIdx) const {
            return static_cast<TagType>((packed >> (tagIdx * bitsPerTag)) & fpMask);
        }

        __host__ __device__ __forceinline__ WordType
        replaceTag(WordType packed, size_t tagIdx, TagType newTag) const {
            size_t shift = tagIdx * bitsPerTag;
            WordType cleared = packed & ~(static_cast<WordType>(fpMask) << shift);
            return cleared | (static_cast<WordType>(newTag) << shift);
        }

        /// High (overflow) bit of every slot in a word.
        static constexpr WordType highBits =
            detail::replicateTag<TagType, WordType>(static_cast<TagType>(TagType(1) << (bitsPerTag - 1)));

        /// Low bit of every slot in a word.
        static constexpr WordType laneOnes =
            detail::replicateTag<TagType, WordType>(static_cast<TagType>(1));

        /// Marks slots whose fingerprint is zero (empty), ignoring overflow bits.
        /// Setting each lane's MSB prevents cross-lane borrows when subtracting 1.
        __host__ __device__ __forceinline__ static constexpr WordType fpZeroMask(WordType v) {
            return ~((v | highBits) - laneOnes) & highBits;
        }

        /**
         * Overflow mask: a tag with fingerprint `fp` that leaves this bucket for its other
         * candidate (or skips it) sets this bit first. Lookups and deletes that miss here only
         * need the other bucket if it is set. Bits are only cleared by `clear()`.
         */
        __host__ __device__ static constexpr size_t overflowWord(TagType fp) {
            return (fp & (bucketSize - 1)) / tagsPerWord;
        }

        __host__ __device__ static constexpr WordType overflowBit(TagType fp) {
            return WordType(1) << ((fp & (tagsPerWord - 1)) * bitsPerTag + bitsPerTag - 1);
        }

        /**
         * @brief Checks an array of loaded words for a matching tag using SWAR.
         */
        template <size_t N>
        __device__ __forceinline__ static bool
        checkWords(const WordType (&loaded)[N], WordType replicatedTag) {
            WordType noMatch = highBits;
            _Pragma("unroll")
            for (size_t j = 0; j < N; ++j) {
                noMatch &= ((loaded[j] ^ replicatedTag) | highBits) - laneOnes;
            }
            return noMatch != highBits;
        }

        /// Ors this tag's overflow bit from the words loaded at [startIdx, startIdx + N).
        template <size_t N>
        __device__ __forceinline__ static void
        noteOverflow(const WordType (&loaded)[N], size_t startIdx, TagType tag, bool* overflow) {
            if (overflow == nullptr) {
                return;
            }
            const size_t word = overflowWord(tag);
            _Pragma("unroll")
            for (size_t j = 0; j < N; ++j) {
                if (startIdx + j == word && (loaded[j] & overflowBit(tag))) {
                    *overflow = true;
                }
            }
        }

        /**
         * @brief Loads words using 128-bit vectorized loads into a fixed-size array.
         */
        template <size_t N>
        __device__ __forceinline__ void load128Bit(size_t startIdx, WordType (&out)[N]) const {
            static_assert(N == 2 || N == 4, "128-bit loads support 2 or 4 words");
            if constexpr (sizeof(WordType) == 4) {
                auto vec = __ldg(reinterpret_cast<const uint4*>(&packedTags[startIdx]));
                out[0] = vec.x;
                out[1] = vec.y;
                out[2] = vec.z;
                out[3] = vec.w;
            } else {
                auto vec = __ldg(reinterpret_cast<const ulonglong2*>(&packedTags[startIdx]));
                out[0] = vec.x;
                out[1] = vec.y;
            }
        }

        /**
         * @brief Checks if a tag is present in the bucket using vectorized loads.
         *        Automatically selects the best load width based on bucket size and
         * architecture.
         *
         * @param overflow If non-null and the tag is absent, set to true when the tag's overflow
         * bit is set, i.e. when the other candidate bucket must be checked too.
         */
        __device__ bool contains(TagType tag, bool* overflow = nullptr) const {
            const WordType replicatedTag = detail::replicateTag<TagType, WordType>(tag);

            // Scalar path
            if constexpr (wordCount == 1) {
                const WordType loaded[1] = {reinterpret_cast<const WordType&>(packedTags[0])};
                noteOverflow(loaded, 0, tag, overflow);
                return checkWords(loaded, replicatedTag);
            }

            const uint32_t startSlot = tag & (bucketSize - 1);
            const size_t startWordIdx = startSlot / tagsPerWord;

#if __CUDA_ARCH__ >= 1000 && !defined(CUCKOO_FILTER_DISABLE_256BIT_LOADS)
            // 256-bit load path
            constexpr size_t wordsPerLoad256 = (sizeof(WordType) == 4) ? 8 : 4;
            if constexpr (wordCount >= wordsPerLoad256) {
                constexpr size_t alignMask = wordsPerLoad256 - 1;
                const size_t startAlignedIdx = startWordIdx & ~alignMask;

                WordType loaded[wordsPerLoad256];
                for (size_t i = 0; i < wordCount / wordsPerLoad256; i++) {
                    const size_t idx = (startAlignedIdx + i * wordsPerLoad256) & (wordCount - 1);
                    detail::load256BitGlobalNC(
                        reinterpret_cast<const WordType*>(&packedTags[idx]), loaded
                    );
                    if (checkWords(loaded, replicatedTag)) {
                        return true;
                    }
                    noteOverflow(loaded, idx, tag, overflow);
                }
                return false;
            }
#endif
            // 128-bit load path
            constexpr size_t wordsPerLoad128 = (sizeof(WordType) == 4) ? 4 : 2;
            if constexpr (wordCount >= wordsPerLoad128) {
                constexpr size_t alignMask = wordsPerLoad128 - 1;
                const size_t startAlignedIdx = startWordIdx & ~alignMask;

                if constexpr (wordCount == 2 * wordsPerLoad128) {
                    // A 32-byte bucket is one sector, so issue both halves together: a
                    // fingerprint in the half probed second then costs no extra round trip.
                    WordType first[wordsPerLoad128];
                    WordType second[wordsPerLoad128];
                    load128Bit(startAlignedIdx, first);
                    load128Bit(startAlignedIdx ^ wordsPerLoad128, second);
                    // `|`, not `||`: a short-circuit lets the compiler sink the second load back
                    // behind the first check.
                    if (checkWords(first, replicatedTag) | checkWords(second, replicatedTag)) {
                        return true;
                    }
                    // The tag's overflow bit sits in its start word, which `first` holds.
                    noteOverflow(first, startAlignedIdx, tag, overflow);
                    return false;
                }

                WordType loaded[wordsPerLoad128];
                for (size_t i = 0; i < wordCount / wordsPerLoad128; i++) {
                    const size_t idx = (startAlignedIdx + i * wordsPerLoad128) & (wordCount - 1);
                    load128Bit(idx, loaded);
                    if (checkWords(loaded, replicatedTag)) {
                        return true;
                    }
                    noteOverflow(loaded, idx, tag, overflow);
                }
                return false;
            }

            return false;
        }
    };

    size_t numBuckets;  ///< Number of buckets in the filter
    Bucket* d_buckets;  ///< Pointer to the device memory for the buckets
    cuda::std::atomic<size_t>*
        d_numOccupied{};  ///< Pointer to the device memory for the occupancy counter

#ifdef CUCKOO_FILTER_COUNT_DELETE_CAS
    cuda::std::atomic<size_t>*
        d_deleteCasAttempts{};  ///< Pointer to device memory for the delete CAS attempt counter
    cuda::std::atomic<size_t>*
        d_deleteCasFailures{};  ///< Pointer to device memory for the failed delete CAS counter
#endif

#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
    cuda::std::atomic<size_t>* d_numEvictions{};  ///< Pointer to device memory for eviction counter
#endif

    size_t h_numOccupied = 0;   ///< Number of occupied buckets in the filter
    uint32_t h_overflow = 0;    ///< Host copy of the region-overflow flag
    bool isCleanEmpty = true;   ///< True while table is guaranteed all-zero (since last clear())
    size_t l2CacheBytes = 0;    ///< L2 size of the device the filter lives on
    size_t maxOptinSmemBytes = 0;  ///< Max opt-in dynamic shared memory per block on this device
    uint32_t smCount = 1;       ///< Number of SMs on the device the filter lives on
    void* d_scratch{};          ///< Reusable device scratch for batch preprocessing
    size_t d_scratchBytes = 0;  ///< Size of d_scratch in bytes
    cudaStream_t auxStream{};     ///< Low-priority stream for overlapping 2-stage sub-scatter
    cudaStream_t shardStream{};   ///< High-priority stream so shard blocks schedule first
    cudaStream_t gatherStream{};  ///< Low-priority stream for overlapping 2-stage sub-gather
    cudaEvent_t scatterDoneEvent{};
    cudaEvent_t subDoneEvents[3]{};
    cudaEvent_t shardDoneEvents[3]{};
    cudaEvent_t gatherDoneEvents[3]{};
    std::mutex scratchMutex;    ///< Serialises host calls that use d_scratch
    /// Device-memory copy of this object, passed to kernels instead of `this` so that device
    /// code reads `d_buckets` and `numBuckets` from GPU memory, not from host memory over the
    /// bus. Valid because every field device code reads is fixed once the constructor finishes.
    Filter* d_self{};

    template <typename H>
    static __host__ __device__ uint64_t hash64(const H& key) {
        return AltBucketPolicy::hash64(key);
    }

    static __host__ __device__ cuda::std::tuple<size_t, TagType>
    getPrimaryBucketAndFP(const T& key, size_t numBuckets) {
        return AltBucketPolicy::getPrimaryBucketAndFP(key, numBuckets);
    }

    static __host__ __device__ cuda::std::tuple<size_t, size_t, TagType, TagType>
    getCandidateBucketsAndFPs(const T& key, size_t numBuckets) {
        return AltBucketPolicy::getCandidateBucketsAndFPs(key, numBuckets);
    }

    /**
     * @brief Computes the alternate bucket for a fingerprint.
     */
    static __host__ __device__ size_t
    getAlternateBucket(size_t bucket, TagType fp, size_t numBuckets) {
        return AltBucketPolicy::getAlternateBucket(bucket, fp, numBuckets);
    }

    /**
     * @brief Computes alternate bucket AND updated fingerprint for choice bit policies.
     * For non-choice-bit policies, returns the original fingerprint unchanged.
     */
    static __host__ __device__ cuda::std::tuple<size_t, TagType>
    getAlternateBucketWithNewFp(size_t bucket, TagType fp, size_t numBuckets) {
        if constexpr (AltBucketPolicy::usesChoiceBit) {
            return AltBucketPolicy::getAlternateBucketWithNewFp(bucket, fp, numBuckets);
        } else {
            return {AltBucketPolicy::getAlternateBucket(bucket, fp, numBuckets), fp};
        }
    }

    /**
     * @brief The number of buckets is enforced to be a power of two in order to allow for
     * efficient modulo on the bucket indices
     */
    static size_t calculateNumBuckets(size_t capacity) {
        return AltBucketPolicy::calculateNumBuckets(capacity);
    }

    Filter(const Filter&) = delete;
    Filter& operator=(const Filter&) = delete;

    /**
     * @brief Constructs a new Cuckoo Filter.
     *
     * Allocates device memory for buckets and occupancy counters.
     *
     * @param capacity Desired capacity (number of items) for the filter.
     */
    explicit Filter(size_t capacity) : numBuckets(calculateNumBuckets(capacity)) {
        CUCKOO_CUDA_CALL(cudaMalloc(&d_buckets, numBuckets * sizeof(Bucket)));
        CUCKOO_CUDA_CALL(cudaMalloc(&d_numOccupied, sizeof(cuda::std::atomic<size_t>)));
#ifdef CUCKOO_FILTER_COUNT_DELETE_CAS
        CUCKOO_CUDA_CALL(cudaMalloc(&d_deleteCasAttempts, sizeof(cuda::std::atomic<size_t>)));
        CUCKOO_CUDA_CALL(cudaMalloc(&d_deleteCasFailures, sizeof(cuda::std::atomic<size_t>)));
#endif
#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
        CUCKOO_CUDA_CALL(cudaMalloc(&d_numEvictions, sizeof(cuda::std::atomic<size_t>)));
#endif

        clear();

        int device = 0;
        int l2Bytes = 0;
        int optinSmem = 0;
        int numSMs = 1;
        CUCKOO_CUDA_CALL(cudaGetDevice(&device));
        CUCKOO_CUDA_CALL(cudaDeviceGetAttribute(&l2Bytes, cudaDevAttrL2CacheSize, device));
        CUCKOO_CUDA_CALL(
            cudaDeviceGetAttribute(&optinSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device)
        );
        CUCKOO_CUDA_CALL(
            cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, device)
        );
        l2CacheBytes = static_cast<size_t>(l2Bytes);
        maxOptinSmemBytes = static_cast<size_t>(optinSmem);
        smCount = static_cast<uint32_t>(std::max(1, numSMs));
        setSortedSharedMemory<detail::RegionOp::Contains>();
        setSortedSharedMemory<detail::RegionOp::Insert>();
        setSortedSharedMemory<detail::RegionOp::Delete>();
        setShardSharedMemory<detail::RegionOp::Contains>();
        setShardSharedMemory<detail::RegionOp::Insert>();
        setShardSharedMemory<detail::RegionOp::Delete>();
        if constexpr (supportsSmemShardConfig() && sizeof(RegionTagType) == 4) {
            constexpr size_t smem2048 = (2048u * 2u + 1u + 8192u) * sizeof(uint32_t);
            constexpr size_t smem4096 = (4096u * 2u + 1u + 16384u) * sizeof(uint32_t);
            if (maxOptinSmemBytes >= smem2048 + 1024) {
                CUCKOO_CUDA_CALL(cudaFuncSetAttribute(
                    detail::directShardScatterKernel<Config, 2048u, 512u, 8192u>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(smem2048)
                ));
            }
            if (maxOptinSmemBytes >= smem4096 + 1024) {
                CUCKOO_CUDA_CALL(cudaFuncSetAttribute(
                    detail::directShardScatterKernel<Config, 4096u, 1024u, 16384u>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(smem4096)
                ));
            }
        }
        int leastPriority = 0;
        int greatestPriority = 0;
        CUCKOO_CUDA_CALL(cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority));
        CUCKOO_CUDA_CALL(
            cudaStreamCreateWithPriority(&auxStream, cudaStreamNonBlocking, leastPriority)
        );
        CUCKOO_CUDA_CALL(
            cudaStreamCreateWithPriority(&shardStream, cudaStreamNonBlocking, greatestPriority)
        );
        CUCKOO_CUDA_CALL(
            cudaStreamCreateWithPriority(&gatherStream, cudaStreamNonBlocking, leastPriority)
        );
        CUCKOO_CUDA_CALL(cudaEventCreateWithFlags(&scatterDoneEvent, cudaEventDisableTiming));
        for (int i = 0; i < 3; ++i) {
            CUCKOO_CUDA_CALL(cudaEventCreateWithFlags(&subDoneEvents[i], cudaEventDisableTiming));
            CUCKOO_CUDA_CALL(cudaEventCreateWithFlags(&shardDoneEvents[i], cudaEventDisableTiming));
            CUCKOO_CUDA_CALL(
                cudaEventCreateWithFlags(&gatherDoneEvents[i], cudaEventDisableTiming)
            );
        }
        CUCKOO_CUDA_CALL(cudaMalloc(&d_self, sizeof(Filter)));
        CUCKOO_CUDA_CALL(cudaMemcpy(d_self, this, sizeof(Filter), cudaMemcpyHostToDevice));
    }

    /**
     * @brief Destroys the Cuckoo Filter.
     *
     * Frees allocated device memory.
     */
    ~Filter() {
        if (d_buckets) {
            CUCKOO_CUDA_CALL(cudaFree(d_buckets));
        }
        if (d_scratch) {
            CUCKOO_CUDA_CALL(cudaFree(d_scratch));
        }
        for (int i = 0; i < 3; ++i) {
            if (subDoneEvents[i]) {
                CUCKOO_CUDA_CALL(cudaEventDestroy(subDoneEvents[i]));
            }
            if (shardDoneEvents[i]) {
                CUCKOO_CUDA_CALL(cudaEventDestroy(shardDoneEvents[i]));
            }
            if (gatherDoneEvents[i]) {
                CUCKOO_CUDA_CALL(cudaEventDestroy(gatherDoneEvents[i]));
            }
        }
        if (scatterDoneEvent) {
            CUCKOO_CUDA_CALL(cudaEventDestroy(scatterDoneEvent));
        }
        if (auxStream) {
            CUCKOO_CUDA_CALL(cudaStreamDestroy(auxStream));
        }
        if (shardStream) {
            CUCKOO_CUDA_CALL(cudaStreamDestroy(shardStream));
        }
        if (gatherStream) {
            CUCKOO_CUDA_CALL(cudaStreamDestroy(gatherStream));
        }
        if (d_self) {
            CUCKOO_CUDA_CALL(cudaFree(d_self));
        }
        if (d_numOccupied) {
            CUCKOO_CUDA_CALL(cudaFree(d_numOccupied));
        }
#ifdef CUCKOO_FILTER_COUNT_DELETE_CAS
        if (d_deleteCasAttempts) {
            CUCKOO_CUDA_CALL(cudaFree(d_deleteCasAttempts));
        }
        if (d_deleteCasFailures) {
            CUCKOO_CUDA_CALL(cudaFree(d_deleteCasFailures));
        }
#endif
#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
        if (d_numEvictions) {
            CUCKOO_CUDA_CALL(cudaFree(d_numEvictions));
        }
#endif
    }

    /**
     * @brief Inserts a batch of keys into the filter.
     *
     * @param d_keys Pointer to device memory containing keys to insert.
     * @param n Number of keys to insert.
     * @param d_output Optional pointer to an output array indicating the success of each key
     * insertion.
     * @param stream CUDA stream to use for the operation.
     * @return size_t Total number of occupied slots after insertion.
     */
    size_t insertMany(
        const T* d_keys,
        const size_t n,
        bool* d_output = nullptr,
        cudaStream_t stream = {}
    ) {
        if (n == 0) {
            return syncOccupiedSlots(stream);
        }
        const bool wasCleanEmpty = isCleanEmpty;
        isCleanEmpty = false;
        if (usePartitioningForMutation(n) &&
            applyByRegion<detail::RegionOp::Insert>(
                d_keys, n, d_output, stream, wasCleanEmpty
            )) {
            return syncOccupiedSlots(stream);
        }

        size_t numBlocks = SDIV(n, blockSize);
        detail::insertKernel<Config>
            <<<numBlocks, blockSize, 0, stream>>>(d_keys, d_output, n, d_self, nullptr);

        return syncOccupiedSlots(stream);
    }

    /// Batch grouped by primary-bucket region, plus what is needed to restore input order.
    struct RegionPartition {
        RegionTagType* tags;             ///< Region-local tags, grouped by region
        uint32_t* counts;                ///< Occupied slots per region
        detail::KeyPlacement placement;  ///< Where each input key went (optional)
        uint32_t* results;               ///< Result bitmap, one bit per slot (optional)
        detail::RegionLayout layout;

        [[nodiscard]] size_t slots() const {
            return static_cast<size_t>(layout.numRegions) * layout.capacity;
        }
    };

    /**
     * @brief log2 of the number of regions batches are grouped into.
     *
     * For mutations (Insert/Delete), when 64 KiB SMEM shards fit within `maxRegions` (up to
     * 1024 shards = 64 MiB), scatter directly into shards in one pass. For read-only Contains
     * (and larger filters), keep at least 256 coarse regions so Pass 1 stays at 3 blocks/SM.
     */
    template <detail::RegionOp Op>
    [[nodiscard]] size_t regionBitsForOp() const {
        constexpr size_t maxLocalBits = sizeof(RegionTagType) * 8 - bitsPerTag;
        const size_t bucketBits = bucketIndexBits();
        if constexpr (supportsSmemShardConfig() && Op != detail::RegionOp::Contains) {
            constexpr size_t shardBits = AltBucketPolicy::altBucketBits;
            if (numBuckets > AltBucketPolicy::shardThresholdBuckets && bucketBits > shardBits &&
                (bucketBits - shardBits) <=
                    static_cast<size_t>(std::countr_zero(detail::maxRegions)) &&
                maxOptinSmemBytes >= detail::shardSmemBytes<Config, Op> + 1024) {
                return bucketBits - shardBits;
            }
        }
        // Keep coarse regions <= 512 KiB where possible (up to 512 regions so regionScatter stays
        // in the fast 3-block/SM path) so regionSortedKernel maintains high warp coalescing.
        const size_t minRegionBits =
            (Op == detail::RegionOp::Contains && sizeInBytes() > (size_t{128} << 20)) ? 9 : 8;
        return std::max<size_t>(
            std::min<size_t>(minRegionBits, bucketBits),
            bucketBits > maxLocalBits ? bucketBits - maxLocalBits : 0
        );
    }

    [[nodiscard]] size_t regionBits() const {
        return regionBitsForOp<detail::RegionOp::Contains>();
    }

    template <detail::RegionOp Op = detail::RegionOp::Contains>
    [[nodiscard]] detail::RegionLayout regionLayout(size_t n) const {
        const size_t bits = regionBitsForOp<Op>();
        const size_t numRegions = size_t{1} << bits;
        // Hashing spreads keys evenly over regions, so 25% headroom plus one scatter tile absorbs
        // normal variance; heavily skewed batches overflow and take the unpartitioned path.
        constexpr size_t tile = blockSize * detail::partitionItemsPerThread;
        const size_t capacity = SDIV(SDIV(n, numRegions) * 5 / 4 + tile, 32) * 32;
        return {
            static_cast<uint32_t>(bucketIndexBits() - bits),
            static_cast<uint32_t>(numRegions),
            static_cast<uint32_t>(capacity),
        };
    }

    template <detail::RegionOp Op>
    [[nodiscard]] bool usePartitioningBase(size_t n) const {
        if (!std::has_single_bit(numBuckets) || n > UINT32_MAX / 2 ||
            (size_t{1} << regionBitsForOp<Op>()) > detail::maxRegions) {
            return false;
        }
        const auto layout = regionLayout<Op>(n);
        return static_cast<size_t>(layout.numRegions) * layout.capacity <= UINT32_MAX;
    }

    /**
     * @brief Whether a read-only batch should be grouped by primary-bucket region.
     */
    [[nodiscard]] bool usePartitioning(size_t n) const {
        return sizeInBytes() > l2CacheBytes && usePartitioningBase<detail::RegionOp::Contains>(n);
    }

    /**
     * @brief Whether a mutating batch (insert/delete) should be grouped by region/shard.
     *
     * Filters larger than half of L2 already thrash L2 during bulk mutations because streaming
     * keys compete with random atomic bucket updates, so dense batches benefit from SMEM shards.
     */
    template <detail::RegionOp Op = detail::RegionOp::Insert>
    [[nodiscard]] bool usePartitioningForMutation(size_t n) const {
        if (sizeInBytes() > l2CacheBytes) {
            return usePartitioningBase<Op>(n);
        }
        if constexpr (supportsSmemShardConfig()) {
            if (n >= numBuckets && numBuckets > AltBucketPolicy::shardThresholdBuckets &&
                maxOptinSmemBytes >= detail::shardSmemBytes<Config, Op> + 1024) {
                return usePartitioningBase<Op>(n);
            }
        }
        return false;
    }

    template <detail::RegionOp Op>
    static void setSortedSharedMemory() {
        CUCKOO_CUDA_CALL(cudaFuncSetAttribute(
            detail::regionSortedKernel<Config, Op>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(detail::sortedSharedBytes<RegionTagType>)
        ));
    }

    template <detail::RegionOp Op>
    void setShardSharedMemory() {
        if constexpr (supportsSmemShardConfig()) {
            if (maxOptinSmemBytes >= detail::shardSmemBytes<Config, Op> + 1024) {
                CUCKOO_CUDA_CALL(cudaFuncSetAttribute(
                    detail::shardSmemKernel<Config, Op>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(detail::shardSmemBytes<Config, Op>)
                ));
            }
        }
    }

    static constexpr bool supportsSmemShardConfig() {
        return AltBucketPolicy::supportsSmemShards && Config::evictionPolicy == EvictionPolicy::BFS;
    }

    template <detail::RegionOp Op>
    [[nodiscard]] bool canUseSmemShards(const detail::RegionLayout& layout) const {
        if constexpr (!supportsSmemShardConfig()) {
            return false;
        } else {
            constexpr uint32_t shardBits = static_cast<uint32_t>(AltBucketPolicy::altBucketBits);
            if (numBuckets <= AltBucketPolicy::shardThresholdBuckets ||
                maxOptinSmemBytes < detail::shardSmemBytes<Config, Op> + 1024 ||
                layout.localBits < shardBits) {
                return false;
            }
            const uint32_t subBits = layout.localBits - shardBits;
            // Direct 1-stage shards (subBits == 0) and 2-stage L2 waves (subBits in 1..5)
            // handle Insert and Delete; Contains stays in regionSortedKernel by default.
            if constexpr (Op == detail::RegionOp::Contains) {
                return false;
            }
            return subBits <= 5;
        }
    }

    /**
     * @brief Groups the batch by region and applies `Op` to it, writing per-key results to
     * `d_output` if non-null. Returns false, having changed nothing, if a region overflowed.
     */
    template <detail::RegionOp Op>
    bool applyByRegion(
        const T* d_keys,
        size_t n,
        bool* d_output,
        cudaStream_t stream,
        bool wasCleanEmpty = false
    ) {
        std::lock_guard<std::mutex> lock(scratchMutex);
        const bool withResults = d_output != nullptr;
        auto aligned = [](size_t bytes) { return SDIV(bytes, 256) * 256; };

        // Direct 1-stage scatter into 2048 or 4096 SMEM shards (128 MiB / 256 MiB filters)
        // when no per-key output is needed, bypassing Stage-2 subScatter completely.
        if constexpr (supportsSmemShardConfig() && Op != detail::RegionOp::Contains &&
                      sizeof(RegionTagType) == 4) {
            constexpr uint32_t directShardBits = static_cast<uint32_t>(AltBucketPolicy::altBucketBits);
            const size_t totalShards = numBuckets >> directShardBits;
            if (!withResults && (totalShards == 2048 || totalShards == 4096) &&
                maxOptinSmemBytes >= detail::shardSmemBytes<Config, Op> + 1024) {
                const size_t smemNeed =
                    (totalShards == 2048 ? (2048u * 2u + 1u + 8192u) : (4096u * 2u + 1u + 16384u)) *
                    sizeof(uint32_t);
                const uint32_t tileKeys = totalShards == 2048 ? 8192u : 16384u;
                const uint32_t directShardCap = static_cast<uint32_t>(
                    SDIV(SDIV(n, totalShards) * 4 / 3 + 2048, 32) * 32
                );
                if (maxOptinSmemBytes >= smemNeed + 1024 &&
                    totalShards * directShardCap <= UINT32_MAX) {
                    const size_t tagBytes =
                        aligned(totalShards * directShardCap * sizeof(RegionTagType));
                    const size_t countBytes = aligned((totalShards + 1) * sizeof(uint32_t));
                    char* base = static_cast<char*>(scratch(tagBytes + countBytes, stream));
                    auto* dTags = reinterpret_cast<RegionTagType*>(base);
                    auto* dCounts = reinterpret_cast<uint32_t*>(base + tagBytes);
                    uint32_t* dOverflow = dCounts + totalShards;

                    CUCKOO_CUDA_CALL(
                        cudaMemsetAsync(dCounts, 0, (totalShards + 1) * sizeof(uint32_t), stream)
                    );
                    if (totalShards == 2048) {
                        detail::directShardScatterKernel<Config, 2048u, 512u, 8192u>
                            <<<SDIV(n, tileKeys), 512, smemNeed, stream>>>(
                                d_keys, n, numBuckets, directShardBits, directShardCap, dCounts,
                                dTags, dOverflow
                            );
                    } else {
                        detail::directShardScatterKernel<Config, 4096u, 1024u, 16384u>
                            <<<SDIV(n, tileKeys), 1024, smemNeed, stream>>>(
                                d_keys, n, numBuckets, directShardBits, directShardCap, dCounts,
                                dTags, dOverflow
                            );
                    }
                    const detail::RegionLayout directLayout{
                        directShardBits,
                        static_cast<uint32_t>(totalShards),
                        directShardCap,
                    };
                    detail::shardSmemKernel<Config, Op>
                        <<<static_cast<uint32_t>(totalShards),
                           detail::shardThreads,
                           detail::shardSmemBytes<Config, Op>,
                           stream>>>(
                            dTags,
                            dCounts,
                            directLayout,
                            0u,
                            1u,
                            0u,
                            directShardBits,
                            directShardCap,
                            directShardCap,
                            dCounts,
                            nullptr,
                            wasCleanEmpty,
                            d_self
                        );
                    CUCKOO_CUDA_CALL(cudaMemcpyAsync(
                        &h_overflow, dOverflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream
                    ));
                    CUCKOO_CUDA_CALL(cudaStreamSynchronize(stream));
                    return h_overflow == 0;
                }
            }
        }

        const auto layout = regionLayout<Op>(n);
        const bool useShards = canUseSmemShards<Op>(layout);

        uint32_t numSub = 1;
        uint32_t subBits = 0;
        uint32_t shardBits = 0;
        uint32_t shardCap = 0;
        uint32_t regionSubCap = 0;
        uint32_t waveRegions = 0;
        size_t subTagsBytes = 0;
        size_t subKeyRunBytes = 0;
        size_t subRunSlotBytes = 0;
        size_t subResultsBytes = 0;
        size_t shardCountsBytes = 0;
        size_t extraBytes = 0;

        if constexpr (supportsSmemShardConfig()) {
            if (useShards) {
                shardBits = static_cast<uint32_t>(AltBucketPolicy::altBucketBits);
                subBits = layout.localBits - shardBits;
                numSub = 1u << subBits;
                if (subBits > 0) {
                    const size_t totalShards = static_cast<size_t>(layout.numRegions) * numSub;
                    const size_t expectedPerShard = SDIV(n, totalShards);
                    shardCap = static_cast<uint32_t>(
                        SDIV(expectedPerShard * 4 / 3 + 2048, 32) * 32
                    );
                    shardCap = std::min(shardCap, layout.capacity);
                    regionSubCap = shardCap * numSub;
                    const uint32_t tilesPerRegion =
                        SDIV(layout.capacity, detail::subScatterTileSize);

                    // Multi-buffered L2 waves: size each ring buffer so every wave saturates
                    // the SMs while staying comfortably inside L2 alongside bucket traffic.
                    const uint32_t maxRingBufs = withResults ? 3u : 2u;
                    const size_t expectedPerRegion = SDIV(n, layout.numRegions);
                    const size_t perRegionActiveBytes =
                        (withResults ? expectedPerRegion : static_cast<size_t>(regionSubCap)) *
                            sizeof(RegionTagType) +
                        (withResults
                             ? expectedPerRegion * sizeof(uint16_t) +
                                   static_cast<size_t>(tilesPerRegion) * numSub * sizeof(uint32_t) +
                                   SDIV(expectedPerRegion, 32) * sizeof(uint32_t)
                             : 0);
                    const size_t l2FracNum = withResults ? 7 : 3;
                    const size_t l2FracDen = withResults ? 8 : 4;
                    const size_t perBufL2Budget = std::max<size_t>(
                        (l2CacheBytes * l2FracNum / l2FracDen) / maxRingBufs,
                        perRegionActiveBytes
                    );
                    const uint32_t maxByL2 = static_cast<uint32_t>(std::clamp<size_t>(
                        perBufL2Budget / std::max<size_t>(1, perRegionActiveBytes),
                        1,
                        layout.numRegions
                    ));
                    waveRegions = maxByL2;
                    double bestEff = -1.0;
                    for (uint32_t cand = 1; cand <= maxByL2; ++cand) {
                        const uint32_t blocks = cand * numSub;
                        const uint32_t waves = SDIV(blocks, smCount);
                        const double eff = static_cast<double>(blocks) / (waves * smCount);
                        if (eff > bestEff + 0.03 || (eff >= bestEff - 0.03 && cand > waveRegions)) {
                            bestEff = eff;
                            waveRegions = cand;
                        }
                    }

                    const uint32_t totalWaves = SDIV(layout.numRegions, waveRegions);
                    const uint32_t numBufs = std::min(totalWaves, maxRingBufs);
                    subTagsBytes = aligned(
                        static_cast<size_t>(waveRegions) * regionSubCap * sizeof(RegionTagType)
                    );
                    subKeyRunBytes = withResults
                                         ? aligned(
                                               static_cast<size_t>(waveRegions) * layout.capacity *
                                               sizeof(uint16_t)
                                           )
                                         : 0;
                    subRunSlotBytes =
                        withResults
                            ? aligned(
                                  static_cast<size_t>(waveRegions) * tilesPerRegion * numSub *
                                  sizeof(uint32_t)
                              )
                            : 0;
                    subResultsBytes = withResults
                                          ? aligned(
                                                static_cast<size_t>(waveRegions) *
                                                (regionSubCap / 32u) * sizeof(uint32_t)
                                            )
                                          : 0;
                    shardCountsBytes =
                        aligned(static_cast<size_t>(layout.numRegions) * numSub * sizeof(uint32_t));
                    extraBytes = numBufs * (subTagsBytes + subKeyRunBytes + subRunSlotBytes +
                                            subResultsBytes) +
                                 shardCountsBytes;
                }
            }
        }

        char* extraBase = nullptr;
        const auto part =
            partitionByRegion<Op>(d_keys, n, withResults, stream, extraBytes, &extraBase);
        uint32_t* overflow = part.counts + part.layout.numRegions;

        if constexpr (supportsSmemShardConfig()) {
            if (useShards) {
                if (subBits == 0) {
                    detail::shardSmemKernel<Config, Op>
                        <<<part.layout.numRegions,
                           detail::shardThreads,
                           detail::shardSmemBytes<Config, Op>,
                           stream>>>(
                            part.tags,
                            part.counts,
                            part.layout,
                            0u,
                            1u,
                            0u,
                            shardBits,
                            part.layout.capacity,
                            part.layout.capacity,
                            part.counts,
                            part.results,
                            wasCleanEmpty,
                            d_self
                        );
                } else {
                    const uint32_t maxRingBufs = withResults ? 3u : 2u;
                    const uint32_t totalWaves = SDIV(part.layout.numRegions, waveRegions);
                    const uint32_t numBufs = std::min(totalWaves, maxRingBufs);
                    const size_t bufStride =
                        subTagsBytes + subKeyRunBytes + subRunSlotBytes + subResultsBytes;
                    RegionTagType* subTagsBuf[3];
                    uint16_t* subKeyRunBuf[3];
                    uint32_t* subRunSlotBuf[3];
                    uint32_t* subResultsBuf[3];
                    for (uint32_t b = 0; b < 3u; ++b) {
                        char* const slot = extraBase + (b < numBufs ? b * bufStride : 0);
                        subTagsBuf[b] = reinterpret_cast<RegionTagType*>(slot);
                        subKeyRunBuf[b] = withResults
                                              ? reinterpret_cast<uint16_t*>(slot + subTagsBytes)
                                              : nullptr;
                        subRunSlotBuf[b] =
                            withResults
                                ? reinterpret_cast<uint32_t*>(slot + subTagsBytes + subKeyRunBytes)
                                : nullptr;
                        subResultsBuf[b] = withResults
                                               ? reinterpret_cast<uint32_t*>(
                                                     slot + subTagsBytes + subKeyRunBytes +
                                                     subRunSlotBytes
                                                 )
                                               : nullptr;
                    }
                    auto* shardCountsAll = reinterpret_cast<uint32_t*>(
                        extraBase + numBufs * bufStride
                    );
                    CUCKOO_CUDA_CALL(cudaMemsetAsync(
                        shardCountsAll,
                        0,
                        static_cast<size_t>(part.layout.numRegions) * numSub * sizeof(uint32_t),
                        stream
                    ));

                    const uint32_t tilesPerRegion =
                        SDIV(part.layout.capacity, detail::subScatterTileSize);

                    const bool overlapStreams = (numBufs >= 2u);
                    const cudaStream_t scatterStream = overlapStreams ? auxStream : stream;
                    const cudaStream_t execStream = overlapStreams ? shardStream : stream;
                    const cudaStream_t gathStream = overlapStreams ? gatherStream : stream;
                    if (overlapStreams) {
                        CUCKOO_CUDA_CALL(cudaEventRecord(scatterDoneEvent, stream));
                        CUCKOO_CUDA_CALL(cudaStreamWaitEvent(auxStream, scatterDoneEvent, 0));
                        CUCKOO_CUDA_CALL(cudaStreamWaitEvent(shardStream, scatterDoneEvent, 0));
                        if (withResults) {
                            CUCKOO_CUDA_CALL(
                                cudaStreamWaitEvent(gatherStream, scatterDoneEvent, 0)
                            );
                        }
                    }

                    uint32_t waveIdx = 0;
                    for (uint32_t rStart = 0; rStart < part.layout.numRegions;
                         rStart += waveRegions, ++waveIdx) {
                        const uint32_t w = std::min(waveRegions, part.layout.numRegions - rStart);
                        const uint32_t buf = waveIdx % numBufs;
                        uint32_t* const waveShardCounts =
                            shardCountsAll + static_cast<size_t>(rStart) * numSub;

                        if (overlapStreams && waveIdx >= numBufs) {
                            CUCKOO_CUDA_CALL(cudaStreamWaitEvent(
                                auxStream,
                                withResults ? gatherDoneEvents[buf] : shardDoneEvents[buf],
                                0
                            ));
                        }
                        if (withResults) {
                            detail::subScatterStagedKernel<Config, true>
                                <<<w * tilesPerRegion, 256, 0, scatterStream>>>(
                                    part.tags,
                                    part.counts,
                                    part.layout,
                                    rStart,
                                    tilesPerRegion,
                                    numSub,
                                    shardBits,
                                    shardCap,
                                    regionSubCap,
                                    subTagsBuf[buf],
                                    subKeyRunBuf[buf],
                                    subRunSlotBuf[buf],
                                    waveShardCounts,
                                    overflow
                                );
                        } else {
                            detail::subScatterStagedKernel<Config, false>
                                <<<w * tilesPerRegion, 256, 0, scatterStream>>>(
                                    part.tags,
                                    part.counts,
                                    part.layout,
                                    rStart,
                                    tilesPerRegion,
                                    numSub,
                                    shardBits,
                                    shardCap,
                                    regionSubCap,
                                    subTagsBuf[buf],
                                    nullptr,
                                    nullptr,
                                    waveShardCounts,
                                    overflow
                                );
                        }
                        if (overlapStreams) {
                            CUCKOO_CUDA_CALL(cudaEventRecord(subDoneEvents[buf], auxStream));
                            CUCKOO_CUDA_CALL(
                                cudaStreamWaitEvent(execStream, subDoneEvents[buf], 0)
                            );
                        }
                        detail::shardSmemKernel<Config, Op>
                            <<<w * numSub,
                               detail::shardThreads,
                               detail::shardSmemBytes<Config, Op>,
                               execStream>>>(
                                subTagsBuf[buf],
                                part.counts,
                                part.layout,
                                rStart,
                                numSub,
                                subBits,
                                shardBits,
                                shardCap,
                                regionSubCap,
                                waveShardCounts,
                                subResultsBuf[buf],
                                wasCleanEmpty,
                                d_self
                            );
                        if (overlapStreams) {
                            CUCKOO_CUDA_CALL(cudaEventRecord(shardDoneEvents[buf], execStream));
                        }
                        if (withResults) {
                            if (overlapStreams) {
                                CUCKOO_CUDA_CALL(
                                    cudaStreamWaitEvent(gathStream, shardDoneEvents[buf], 0)
                                );
                            }
                            detail::subGatherKernel<Config>
                                <<<w * tilesPerRegion, 128, 0, gathStream>>>(
                                    subKeyRunBuf[buf],
                                    subRunSlotBuf[buf],
                                    subResultsBuf[buf],
                                    part.counts,
                                    part.layout,
                                    rStart,
                                    tilesPerRegion,
                                    numSub,
                                    regionSubCap,
                                    part.results
                                );
                            if (overlapStreams) {
                                CUCKOO_CUDA_CALL(
                                    cudaEventRecord(gatherDoneEvents[buf], gathStream)
                                );
                            }
                        }
                    }
                    if (overlapStreams && waveIdx > 0u) {
                        const uint32_t lastBuf = (waveIdx - 1u) % numBufs;
                        CUCKOO_CUDA_CALL(cudaStreamWaitEvent(
                            stream,
                            withResults ? gatherDoneEvents[lastBuf] : shardDoneEvents[lastBuf],
                            0
                        ));
                    }
                }
            } else {
                constexpr uint32_t chunk = detail::sortedChunk<RegionTagType>;
                detail::regionSortedKernel<Config, Op>
                    <<<part.layout.numRegions * SDIV(part.layout.capacity, chunk),
                       detail::sortedThreads,
                       detail::sortedSharedBytes<RegionTagType>,
                       stream>>>(part.tags, part.counts, part.layout, part.results, d_self);
            }
        } else {
            constexpr uint32_t chunk = detail::sortedChunk<RegionTagType>;
            detail::regionSortedKernel<Config, Op>
                <<<part.layout.numRegions * SDIV(part.layout.capacity, chunk),
                   detail::sortedThreads,
                   detail::sortedSharedBytes<RegionTagType>,
                   stream>>>(part.tags, part.counts, part.layout, part.results, d_self);
        }

        if (withResults) {
            constexpr size_t tile = blockSize * detail::partitionItemsPerThread;
            const uint32_t numRegions = part.layout.numRegions;
            detail::gatherBitmapKernel<Config>
                <<<SDIV(n, tile),
                   tile / detail::gatherItemsPerThread,
                   numRegions * sizeof(uint32_t),
                   stream>>>(part.results, part.placement, numRegions, overflow, d_output, n);
        }
        CUCKOO_CUDA_CALL(
            cudaMemcpyAsync(&h_overflow, overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream)
        );
        // The partition lives in scratch, which the next batch may reuse once the lock is gone.
        CUCKOO_CUDA_CALL(cudaStreamSynchronize(stream));
        return h_overflow == 0;
    }

    /**
     * @brief Hashes `d_keys` and scatters them into fixed-capacity regions by primary bucket.
     */
    template <detail::RegionOp Op = detail::RegionOp::Contains>
    RegionPartition partitionByRegion(
        const T* d_keys,
        size_t n,
        bool withResults,
        cudaStream_t stream,
        size_t extraBytes = 0,
        char** extraOut = nullptr
    ) {
        const auto layout = regionLayout<Op>(n);
        const size_t slots = static_cast<size_t>(layout.numRegions) * layout.capacity;

        auto aligned = [](size_t bytes) { return SDIV(bytes, 256) * 256; };
        constexpr size_t tile = blockSize * detail::partitionItemsPerThread;
        const size_t tileBins = SDIV(n, tile) * layout.numRegions;
        const size_t tagBytes = aligned(slots * sizeof(RegionTagType));
        const size_t countBytes = aligned((layout.numRegions + 1) * sizeof(uint32_t));
        const size_t keyRunBytes = withResults ? aligned(n * sizeof(uint16_t)) : 0;
        const size_t runSlotBytes = withResults ? aligned(tileBins * sizeof(uint32_t)) : 0;
        const size_t resultBytes = withResults ? aligned(SDIV(slots, 32) * sizeof(uint32_t)) : 0;
        const size_t partBytes = tagBytes + countBytes + keyRunBytes + runSlotBytes + resultBytes;

        char* base = static_cast<char*>(scratch(partBytes + extraBytes, stream));
        if (extraOut != nullptr) {
            *extraOut = base + partBytes;
        }
        char* const keyRun = base + tagBytes + countBytes;
        char* const runSlot = keyRun + keyRunBytes;
        char* const results = runSlot + runSlotBytes;
        RegionPartition part{
            reinterpret_cast<RegionTagType*>(base),
            reinterpret_cast<uint32_t*>(base + tagBytes),
            withResults ? detail::KeyPlacement{
                              reinterpret_cast<uint16_t*>(keyRun),
                              reinterpret_cast<uint32_t*>(runSlot),
                          }
                        : detail::KeyPlacement{},
            withResults ? reinterpret_cast<uint32_t*>(results) : nullptr,
            layout,
        };
        uint32_t* d_overflow = part.counts + layout.numRegions;

        CUCKOO_CUDA_CALL(
            cudaMemsetAsync(part.counts, 0, (layout.numRegions + 1) * sizeof(uint32_t), stream)
        );
        if (layout.numRegions > 512) {
            detail::regionScatterKernel<Config, true>
                <<<SDIV(n, tile), blockSize, 3 * layout.numRegions * sizeof(uint32_t), stream>>>(
                    d_keys, n, numBuckets, layout, part.counts, part.tags, part.placement, d_overflow
                );
        } else {
            detail::regionScatterKernel<Config, false>
                <<<SDIV(n, tile), blockSize, 3 * layout.numRegions * sizeof(uint32_t), stream>>>(
                    d_keys, n, numBuckets, layout, part.counts, part.tags, part.placement, d_overflow
                );
        }
        return part;
    }

    /**
     * @brief Returns a device scratch buffer of at least `bytes`, reused across calls.
     *
     * Kept for the filter's lifetime because allocating gigabytes per batch costs more than the
     * batch itself. Growing waits for `stream` so in-flight users of the old buffer finish first.
     */
    void* scratch(size_t bytes, cudaStream_t stream) {
        if (bytes > d_scratchBytes) {
            CUCKOO_CUDA_CALL(cudaStreamSynchronize(stream));
            if (d_scratch) {
                CUCKOO_CUDA_CALL(cudaFree(d_scratch));
                d_scratch = nullptr;
                d_scratchBytes = 0;
            }
            CUCKOO_CUDA_CALL(cudaMalloc(&d_scratch, bytes));
            d_scratchBytes = bytes;
        }
        return d_scratch;
    }

    /// log2(numBuckets); numBuckets is always a power of two.
    [[nodiscard]] size_t bucketIndexBits() const {
        return static_cast<size_t>(std::countr_zero(numBuckets));
    }

#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
    /**
     * @brief Inserts a batch of keys and records per-attempt eviction counts.
     *
     * @param d_keys Pointer to device memory containing keys to insert.
     * @param n Number of keys to insert.
     * @param d_evictionAttempts Device output array of size n. Each entry stores the number of
     * evictions performed by the corresponding insertion attempt.
     * @param d_output Optional pointer to an output array indicating per-key insertion success.
     * @param stream CUDA stream to use for the operation.
     * @return size_t Total number of occupied slots after insertion.
     */
    size_t insertManyWithEvictionCounts(
        const T* d_keys,
        const size_t n,
        uint32_t* d_evictionAttempts,
        bool* d_output = nullptr,
        cudaStream_t stream = {}
    ) {
        if (n > 0) {
            isCleanEmpty = false;
        }
        size_t numBlocks = SDIV(n, blockSize);
        detail::insertKernel<Config>
            <<<numBlocks, blockSize, 0, stream>>>(d_keys, d_output, n, d_self, d_evictionAttempts);

        return syncOccupiedSlots(stream);
    }
#endif

    /**
     * @brief This pre-sorts the input keys based on the primary bucket index to allow for
     * coalesced memory access when you later insert them into the filter.
     *
     * @param d_keys Pointer to device memory array of keys to insert
     * @param n Number of keys to insert
     * @param d_output Optional pointer to an output array indicating the success of each key
     * insertion.
     * @param stream CUDA stream to use for the operation.
     * @return size_t Updated number of occupied slots in the filter
     */
    size_t insertManySorted(
        const T* d_keys,
        const size_t n,
        bool* d_output = nullptr,
        cudaStream_t stream = {}
    ) {
        if (n > 0) {
            isCleanEmpty = false;
        }
        PackedTagType* d_packedTags;

        CUCKOO_CUDA_CALL(cudaMallocAsync(&d_packedTags, n * sizeof(PackedTagType), stream));

        size_t numBlocks = SDIV(n, blockSize);

        detail::computePackedTagsKernel<Config>
            <<<numBlocks, blockSize, 0, stream>>>(d_keys, d_packedTags, n, numBuckets);

        void* d_tempStorage = nullptr;
        size_t tempStorageBytes = 0;

        cub::DeviceRadixSort::SortKeys(
            d_tempStorage,
            tempStorageBytes,
            d_packedTags,
            d_packedTags,
            n,
            0,
            sizeof(PackedTagType) * 8,
            stream
        );

        CUCKOO_CUDA_CALL(cudaMallocAsync(&d_tempStorage, tempStorageBytes, stream));

        cub::DeviceRadixSort::SortKeys(
            d_tempStorage,
            tempStorageBytes,
            d_packedTags,
            d_packedTags,
            n,
            0,
            sizeof(PackedTagType) * 8,
            stream
        );

        CUCKOO_CUDA_CALL(cudaFreeAsync(d_tempStorage, stream));

        detail::insertKernelSorted<Config>
            <<<numBlocks, blockSize, 0, stream>>>(d_packedTags, d_output, n, d_self, nullptr);

        CUCKOO_CUDA_CALL(cudaFreeAsync(d_packedTags, stream));
        return syncOccupiedSlots(stream);
    }

#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
    /**
     * @brief Inserts a pre-sorted batch of keys and records per-attempt eviction counts.
     *
     * @param d_keys Pointer to device memory containing keys to insert.
     * @param n Number of keys to insert.
     * @param d_evictionAttempts Device output array of size n. Each entry stores the number of
     * evictions performed by the corresponding insertion attempt.
     * @param d_output Optional pointer to an output array indicating per-key insertion success.
     * @param stream CUDA stream to use for the operation.
     * @return size_t Updated number of occupied slots in the filter.
     */
    size_t insertManySortedWithEvictionCounts(
        const T* d_keys,
        const size_t n,
        uint32_t* d_evictionAttempts,
        bool* d_output = nullptr,
        cudaStream_t stream = {}
    ) {
        if (n > 0) {
            isCleanEmpty = false;
        }
        PackedTagType* d_packedTags;

        CUCKOO_CUDA_CALL(cudaMallocAsync(&d_packedTags, n * sizeof(PackedTagType), stream));

        size_t numBlocks = SDIV(n, blockSize);

        detail::computePackedTagsKernel<Config>
            <<<numBlocks, blockSize, 0, stream>>>(d_keys, d_packedTags, n, numBuckets);

        void* d_tempStorage = nullptr;
        size_t tempStorageBytes = 0;

        cub::DeviceRadixSort::SortKeys(
            d_tempStorage,
            tempStorageBytes,
            d_packedTags,
            d_packedTags,
            n,
            0,
            sizeof(PackedTagType) * 8,
            stream
        );

        CUCKOO_CUDA_CALL(cudaMallocAsync(&d_tempStorage, tempStorageBytes, stream));

        cub::DeviceRadixSort::SortKeys(
            d_tempStorage,
            tempStorageBytes,
            d_packedTags,
            d_packedTags,
            n,
            0,
            sizeof(PackedTagType) * 8,
            stream
        );

        CUCKOO_CUDA_CALL(cudaFreeAsync(d_tempStorage, stream));

        detail::insertKernelSorted<Config><<<numBlocks, blockSize, 0, stream>>>(
            d_packedTags, d_output, n, d_self, d_evictionAttempts
        );

        CUCKOO_CUDA_CALL(cudaFreeAsync(d_packedTags, stream));
        return syncOccupiedSlots(stream);
    }
#endif

    /**
     * @brief Checks for the existence of a batch of keys.
     *
     * @param d_keys Pointer to device memory containing keys to check.
     * @param n Number of keys to check.
     * @param d_output Pointer to device memory to store results (true/false).
     * @param stream CUDA stream to use for the operation.
     */
    void containsMany(const T* d_keys, const size_t n, bool* d_output, cudaStream_t stream = {}) {
        if (n == 0) {
            return;
        }
        if (usePartitioning(n) &&
            applyByRegion<detail::RegionOp::Contains>(d_keys, n, d_output, stream)) {
            return;
        }

        size_t numBlocks = SDIV(n, blockSize);
        detail::containsKernel<Config>
            <<<numBlocks, blockSize, 0, stream>>>(d_keys, d_output, n, d_self);

        CUCKOO_CUDA_CALL(cudaStreamSynchronize(stream));
    }

    /**
     * @brief Tries to remove a set of keys from the filter. If the key is not present, it is
     * ignored.
     *
     * @param d_keys Pointer to the array of keys to remove
     * @param n Number of keys to remove
     * @param d_output Optional pointer to an output array indicating the success of each key
     * removal
     * @param stream CUDA stream to use for the operation
     * @return size_t Updated number of occupied slots in the filter
     */
    size_t deleteMany(
        const T* d_keys,
        const size_t n,
        bool* d_output = nullptr,
        cudaStream_t stream = {}
    ) {
        if (n == 0) {
            return syncOccupiedSlots(stream);
        }
        if (n >= numBuckets && usePartitioningForMutation<detail::RegionOp::Delete>(n) &&
            applyByRegion<detail::RegionOp::Delete>(d_keys, n, d_output, stream)) {
            return syncOccupiedSlots(stream);
        }
        size_t numBlocks = SDIV(n, blockSize);
        detail::deleteKernel<Config>
            <<<numBlocks, blockSize, 0, stream>>>(d_keys, d_output, n, d_self);

        return syncOccupiedSlots(stream);
    }

    /**
     * @brief Inserts keys from a Thrust device vector.
     * @param d_keys Vector of keys to insert.
     * @param d_output Vector to store results (bool). Resized if necessary.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t insertMany(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<bool>& d_output,
        cudaStream_t stream = {}
    ) {
        if (d_output.size() != d_keys.size()) {
            d_output.resize(d_keys.size());
        }
        return insertMany(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            thrust::raw_pointer_cast(d_output.data()),
            stream
        );
    }

    /**
     * @brief Inserts keys from a Thrust device vector (uint8_t output).
     * @param d_keys Vector of keys to insert.
     * @param d_output Vector to store results (uint8_t). Resized if necessary.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t insertMany(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<uint8_t>& d_output,
        cudaStream_t stream = {}
    ) {
        if (d_output.size() != d_keys.size()) {
            d_output.resize(d_keys.size());
        }
        return insertMany(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            reinterpret_cast<bool*>(thrust::raw_pointer_cast(d_output.data())),
            stream
        );
    }

    /**
     * @brief Inserts keys from a Thrust device vector without outputting results.
     * @param d_keys Vector of keys to insert.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t insertMany(const thrust::device_vector<T>& d_keys, cudaStream_t stream = {}) {
        return insertMany(thrust::raw_pointer_cast(d_keys.data()), d_keys.size(), nullptr, stream);
    }

#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
    /**
     * @brief Inserts keys from a Thrust device vector and records per-attempt eviction counts.
     * @param d_keys Vector of keys to insert.
     * @param d_evictionAttempts Vector to store per-key eviction counts. Resized if necessary.
     * @param d_output Optional vector to store per-key insertion success. Resized if necessary.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t insertManyWithEvictionCounts(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<uint32_t>& d_evictionAttempts,
        thrust::device_vector<uint8_t>* d_output = nullptr,
        cudaStream_t stream = {}
    ) {
        if (d_evictionAttempts.size() != d_keys.size()) {
            d_evictionAttempts.resize(d_keys.size());
        }

        bool* d_outputPtr = nullptr;
        if (d_output != nullptr) {
            if (d_output->size() != d_keys.size()) {
                d_output->resize(d_keys.size());
            }
            d_outputPtr = reinterpret_cast<bool*>(thrust::raw_pointer_cast(d_output->data()));
        }

        return insertManyWithEvictionCounts(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            thrust::raw_pointer_cast(d_evictionAttempts.data()),
            d_outputPtr,
            stream
        );
    }
#endif

    /**
     * @brief Inserts keys from a Thrust device vector, sorting them first.
     * @param d_keys Vector of keys to insert.
     * @param d_output Vector to store results (bool). Resized if necessary.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t insertManySorted(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<bool>& d_output,
        cudaStream_t stream = {}
    ) {
        if (d_output.size() != d_keys.size()) {
            d_output.resize(d_keys.size());
        }
        return insertManySorted(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            thrust::raw_pointer_cast(d_output.data()),
            stream
        );
    }

    /**
     * @brief Inserts keys from a Thrust device vector, sorting them first (uint8_t output).
     * @param d_keys Vector of keys to insert.
     * @param d_output Vector to store results (uint8_t). Resized if necessary.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t insertManySorted(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<uint8_t>& d_output,
        cudaStream_t stream = {}
    ) {
        if (d_output.size() != d_keys.size()) {
            d_output.resize(d_keys.size());
        }
        return insertManySorted(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            reinterpret_cast<bool*>(thrust::raw_pointer_cast(d_output.data())),
            stream
        );
    }

    /**
     * @brief Inserts keys from a Thrust device vector, sorting them first, without outputting
     * results.
     * @param d_keys Vector of keys to insert.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t insertManySorted(const thrust::device_vector<T>& d_keys, cudaStream_t stream = {}) {
        return insertManySorted(
            thrust::raw_pointer_cast(d_keys.data()), d_keys.size(), nullptr, stream
        );
    }

#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
    /**
     * @brief Inserts keys from a Thrust device vector, sorting first, and records per-attempt
     * eviction counts.
     * @param d_keys Vector of keys to insert.
     * @param d_evictionAttempts Vector to store per-key eviction counts. Resized if necessary.
     * @param d_output Optional vector to store per-key insertion success. Resized if necessary.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t insertManySortedWithEvictionCounts(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<uint32_t>& d_evictionAttempts,
        thrust::device_vector<uint8_t>* d_output = nullptr,
        cudaStream_t stream = {}
    ) {
        if (d_evictionAttempts.size() != d_keys.size()) {
            d_evictionAttempts.resize(d_keys.size());
        }

        bool* d_outputPtr = nullptr;
        if (d_output != nullptr) {
            if (d_output->size() != d_keys.size()) {
                d_output->resize(d_keys.size());
            }
            d_outputPtr = reinterpret_cast<bool*>(thrust::raw_pointer_cast(d_output->data()));
        }

        return insertManySortedWithEvictionCounts(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            thrust::raw_pointer_cast(d_evictionAttempts.data()),
            d_outputPtr,
            stream
        );
    }
#endif

    /**
     * @brief Checks for existence of keys in a Thrust device vector.
     * @param d_keys Vector of keys to check.
     * @param d_output Vector to store results (bool). Resized if necessary.
     * @param stream CUDA stream.
     */
    void containsMany(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<bool>& d_output,
        cudaStream_t stream = {}
    ) {
        if (d_output.size() != d_keys.size()) {
            d_output.resize(d_keys.size());
        }
        containsMany(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            thrust::raw_pointer_cast(d_output.data()),
            stream
        );
    }

    /**
     * @brief Checks for existence of keys in a Thrust device vector (uint8_t output).
     * @param d_keys Vector of keys to check.
     * @param d_output Vector to store results (uint8_t). Resized if necessary.
     * @param stream CUDA stream.
     */
    void containsMany(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<uint8_t>& d_output,
        cudaStream_t stream = {}
    ) {
        if (d_output.size() != d_keys.size()) {
            d_output.resize(d_keys.size());
        }
        containsMany(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            reinterpret_cast<bool*>(thrust::raw_pointer_cast(d_output.data())),
            stream
        );
    }

    /**
     * @brief Deletes keys in a Thrust device vector.
     * @param d_keys Vector of keys to delete.
     * @param d_output Vector to store results (bool). Resized if necessary.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t deleteMany(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<bool>& d_output,
        cudaStream_t stream = {}
    ) {
        if (d_output.size() != d_keys.size()) {
            d_output.resize(d_keys.size());
        }
        return deleteMany(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            thrust::raw_pointer_cast(d_output.data()),
            stream
        );
    }

    /**
     * @brief Deletes keys in a Thrust device vector (uint8_t output).
     * @param d_keys Vector of keys to delete.
     * @param d_output Vector to store results (uint8_t). Resized if necessary.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t deleteMany(
        const thrust::device_vector<T>& d_keys,
        thrust::device_vector<uint8_t>& d_output,
        cudaStream_t stream = {}
    ) {
        if (d_output.size() != d_keys.size()) {
            d_output.resize(d_keys.size());
        }
        return deleteMany(
            thrust::raw_pointer_cast(d_keys.data()),
            d_keys.size(),
            reinterpret_cast<bool*>(thrust::raw_pointer_cast(d_output.data())),
            stream
        );
    }

    /**
     * @brief Deletes keys in a Thrust device vector without outputting results.
     * @param d_keys Vector of keys to delete.
     * @param stream CUDA stream.
     * @return size_t Total number of occupied slots.
     */
    size_t deleteMany(const thrust::device_vector<T>& d_keys, cudaStream_t stream = {}) {
        return deleteMany(thrust::raw_pointer_cast(d_keys.data()), d_keys.size(), nullptr, stream);
    }

    /**
     * @brief Clears the filter, removing all items.
     */
    void clear() {
        CUCKOO_CUDA_CALL(cudaMemset(d_buckets, 0, numBuckets * sizeof(Bucket)));
        CUCKOO_CUDA_CALL(cudaMemset(d_numOccupied, 0, sizeof(cuda::std::atomic<size_t>)));
#ifdef CUCKOO_FILTER_COUNT_DELETE_CAS
        CUCKOO_CUDA_CALL(cudaMemset(d_deleteCasAttempts, 0, sizeof(cuda::std::atomic<size_t>)));
        CUCKOO_CUDA_CALL(cudaMemset(d_deleteCasFailures, 0, sizeof(cuda::std::atomic<size_t>)));
#endif
#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
        CUCKOO_CUDA_CALL(cudaMemset(d_numEvictions, 0, sizeof(cuda::std::atomic<size_t>)));
#endif
        h_numOccupied = 0;
        isCleanEmpty = true;
    }

    /**
     * @brief Calculates the current load factor of the filter.
     * @return float Load factor (occupied slots / total capacity).
     */
    [[nodiscard]] float loadFactor() {
        return static_cast<float>(occupiedSlots()) / (numBuckets * bucketSize);
    }

    /**
     * @brief Returns the total number of occupied slots.
     *
     * Retrieves the value from the device counter.
     *
     * @return size_t Number of occupied slots.
     */
    size_t occupiedSlots() {
        CUCKOO_CUDA_CALL(
            cudaMemcpy(&h_numOccupied, d_numOccupied, sizeof(size_t), cudaMemcpyDeviceToHost)
        );
        return h_numOccupied;
    }

    /**
     * @brief Waits for `stream` and returns the occupied-slot count, reading the counter back in
     * the same stream so only one host round trip is needed.
     */
    size_t syncOccupiedSlots(cudaStream_t stream) {
        CUCKOO_CUDA_CALL(cudaMemcpyAsync(
            &h_numOccupied, d_numOccupied, sizeof(size_t), cudaMemcpyDeviceToHost, stream
        ));
        CUCKOO_CUDA_CALL(cudaStreamSynchronize(stream));
        return h_numOccupied;
    }

#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
    /**
     * @brief Returns the total number of evictions performed.
     *
     * Only available when CUCKOO_FILTER_COUNT_EVICTIONS is defined.
     *
     * @return size_t Number of evictions.
     */
    size_t evictionCount() {
        size_t count;
        CUCKOO_CUDA_CALL(
            cudaMemcpy(&count, d_numEvictions, sizeof(size_t), cudaMemcpyDeviceToHost)
        );
        return count;
    }

    /**
     * @brief Resets the eviction counter to zero.
     */
    void resetEvictionCount() {
        CUCKOO_CUDA_CALL(cudaMemset(d_numEvictions, 0, sizeof(cuda::std::atomic<size_t>)));
    }
#endif

#ifdef CUCKOO_FILTER_COUNT_DELETE_CAS
    /**
     * @brief Returns the total number of delete CAS attempts (compare_exchange calls).
     *
     * Only available when CUCKOO_FILTER_COUNT_DELETE_CAS is defined.
     *
     * @return size_t Number of delete CAS attempts.
     */
    size_t deleteCasAttempts() {
        size_t count;
        CUCKOO_CUDA_CALL(
            cudaMemcpy(&count, d_deleteCasAttempts, sizeof(size_t), cudaMemcpyDeviceToHost)
        );
        return count;
    }

    /**
     * @brief Returns the total number of failed delete CAS attempts.
     *
     * Only available when CUCKOO_FILTER_COUNT_DELETE_CAS is defined.
     *
     * @return size_t Number of failed delete CAS attempts.
     */
    size_t deleteCasFailures() {
        size_t count;
        CUCKOO_CUDA_CALL(
            cudaMemcpy(&count, d_deleteCasFailures, sizeof(size_t), cudaMemcpyDeviceToHost)
        );
        return count;
    }

    /**
     * @brief Resets the delete CAS counters to zero.
     */
    void resetDeleteCasCounters() {
        CUCKOO_CUDA_CALL(cudaMemset(d_deleteCasAttempts, 0, sizeof(cuda::std::atomic<size_t>)));
        CUCKOO_CUDA_CALL(cudaMemset(d_deleteCasFailures, 0, sizeof(cuda::std::atomic<size_t>)));
    }
#endif

    /**
     * @brief Returns the total capacity of the filter.
     * @return size_t Total number of slots.
     */
    size_t capacity() {
        return numBuckets * bucketSize;
    }

    /**
     * @brief Returns the number of buckets in the filter.
     * @return size_t Number of buckets.
     */
    [[nodiscard]] size_t getNumBuckets() const {
        return numBuckets;
    }

    /**
     * @brief Returns the size of the filter in bytes.
     * @return size_t Size in bytes.
     */
    [[nodiscard]] size_t sizeInBytes() const {
        return numBuckets * sizeof(Bucket);
    }

    /**
     * @brief Counts occupied slots by iterating over all buckets on the host.
     *
     * This is a slow operation used for verification/debugging.
     *
     * @return size_t Actual number of occupied slots.
     */
    size_t countOccupiedSlots() {
        std::vector<Bucket> h_buckets(numBuckets);

        CUCKOO_CUDA_CALL(cudaMemcpy(
            h_buckets.data(), d_buckets, numBuckets * sizeof(Bucket), cudaMemcpyDeviceToHost
        ));

        size_t occupiedCount = 0;

        for (size_t bucketIdx = 0; bucketIdx < numBuckets; ++bucketIdx) {
            const Bucket& bucket = h_buckets[bucketIdx];

            for (size_t atomicIdx = 0; atomicIdx < Bucket::wordCount; ++atomicIdx) {
                uint64_t packed = reinterpret_cast<const uint64_t&>(bucket.packedTags[atomicIdx]);

                for (size_t tagIdx = 0; tagIdx < Bucket::tagsPerWord; ++tagIdx) {
                    auto tag = bucket.extractTag(packed, tagIdx);

                    if (tag != EMPTY) {
                        occupiedCount++;
                    }
                }
            }
        }

        return occupiedCount;
    }

    template <typename TryWord>
    __device__ __forceinline__ static bool scanBucket(
        Bucket& bucket,
        size_t startWord,
        typename Bucket::WordType replicated,
        TryWord tryWord,
        TagType overflowTag = 0,
        bool* overflowOut = nullptr
    ) {
        using WordType = typename Bucket::WordType;
#if __CUDA_ARCH__ >= 1000 && !defined(CUCKOO_FILTER_DISABLE_256BIT_LOADS)
        constexpr bool wide256 = sizeof(Bucket) == 32 && sizeof(WordType) == 8;
        constexpr bool wide128 = false;
#else
        constexpr bool wide256 = false;
        constexpr bool wide128 = sizeof(Bucket) == 32 && sizeof(WordType) == 8;
#endif
        if constexpr (wide256 || wide128) {
            // Snapshot one 32-byte sector. Every write still validates its word by CAS.
            WordType words[Bucket::wordCount];
            if constexpr (wide256) {
                asm volatile("ld.relaxed.gpu.global.v4.b64 {%0, %1, %2, %3}, [%4];"
                             : "=l"(words[0]), "=l"(words[1]), "=l"(words[2]), "=l"(words[3])
                             : "l"(&bucket.packedTags[0]));
            } else {
                asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];"
                             : "=l"(words[0]), "=l"(words[1])
                             : "l"(&bucket.packedTags[0]));
                asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];"
                             : "=l"(words[2]), "=l"(words[3])
                             : "l"(&bucket.packedTags[2]));
            }
            uint32_t matches = 0;
            _Pragma("unroll")
            for (uint32_t k = 0; k < Bucket::wordCount; ++k) {
                matches |= uint32_t(Bucket::fpZeroMask(words[k] ^ replicated) != 0) << k;
            }
            constexpr uint32_t wordMask = Bucket::wordCount - 1;
            // Rotate the mask to keep the tag-dependent probe order.
            matches = ((matches | (matches << Bucket::wordCount)) >> startWord) &
                      ((1u << Bucket::wordCount) - 1);
            while (matches != 0) {
                const auto step = static_cast<uint32_t>(__ffs(matches) - 1);
                const auto idx = (startWord + step) & wordMask;
                WordType expected = words[0];  // Constant indices keep the snapshot in registers.
                _Pragma("unroll")
                for (uint32_t k = 1; k < Bucket::wordCount; ++k) {
                    expected = idx == k ? words[k] : expected;
                }
                if (tryWord(idx, expected)) {
                    return true;
                }
                matches &= matches - 1;
            }
            Bucket::noteOverflow(words, 0, overflowTag, overflowOut);
        } else {
            for (size_t i = 0; i < Bucket::wordCount; ++i) {
                const size_t idx = (startWord + i) & (Bucket::wordCount - 1);
                const WordType w = bucket.word(idx).load(cuda::memory_order_relaxed);
                if (tryWord(idx, w)) {
                    return true;
                }
                if (overflowOut != nullptr) {
                    const WordType one[1] = {w};
                    Bucket::noteOverflow(one, idx, overflowTag, overflowOut);
                }
            }
        }
        return false;
    }

    /** Removes one matching fingerprint without updating the occupancy counter. */
    __device__ bool tryRemoveAtBucket(size_t bucketIdx, TagType tag, bool* overflow = nullptr) {
        Bucket& bucket = d_buckets[bucketIdx];

        const uint32_t startSlot = tag & (bucketSize - 1);
        const size_t startWord = startSlot / Bucket::tagsPerWord;

        using WordType = typename Bucket::WordType;

        const auto replicated = detail::replicateTag<TagType, WordType>(tag);
#ifndef CUCKOO_FILTER_COUNT_DELETE_CAS
        // Lock-free single-site atomicAnd removal: during deleteMany, slots only transition from
        // tag -> 0 (preserving overflow MSBs), so clearing the matching tag bits with atomicAnd
        // and verifying the returned old slot value equals `tag` eliminates CAS retry loops and
        // false contention between sibling slots in the same word. All array indexing stays
        // compile-time constant so NVCC keeps zero local-memory stack spills.
        if constexpr (Bucket::wordCount <= 8) {
            WordType firstMask = 0;
            size_t firstWord = 0;
            uint32_t matchWordBits = 0u;
            bool ovFound = false;
            const size_t ovW = Bucket::overflowWord(tag);
            const WordType ovBit = Bucket::overflowBit(tag);

            auto inspectWord = [&](size_t w, WordType val) {
                const WordType m = Bucket::fpZeroMask(val ^ replicated);
                if (m != 0) {
                    matchWordBits |= 1u << w;
                    if (firstMask == 0) {
                        firstMask = m;
                        firstWord = w;
                    }
                }
                if (overflow != nullptr && w == ovW && (val & ovBit) != 0) {
                    ovFound = true;
                }
            };

            if constexpr (sizeof(Bucket) >= sizeof(uint4) && (sizeof(Bucket) % sizeof(uint4) == 0)) {
                constexpr size_t vecs = sizeof(Bucket) / sizeof(uint4);
                const auto* const gVec = reinterpret_cast<const uint4*>(bucket.packedTags);
                _Pragma("unroll")
                for (size_t vi = 0; vi < vecs; ++vi) {
                    const uint4 v = gVec[vi];
                    if constexpr (sizeof(WordType) == 8) {
                        inspectWord(vi * 2, (static_cast<uint64_t>(v.y) << 32) | v.x);
                        inspectWord(vi * 2 + 1, (static_cast<uint64_t>(v.w) << 32) | v.z);
                    } else {
                        inspectWord(vi * 4 + 0, v.x);
                        inspectWord(vi * 4 + 1, v.y);
                        inspectWord(vi * 4 + 2, v.z);
                        inspectWord(vi * 4 + 3, v.w);
                    }
                }
            } else {
                _Pragma("unroll")
                for (size_t w = 0; w < Bucket::wordCount; ++w) {
                    inspectWord(w, bucket.word(w).load(cuda::memory_order_relaxed));
                }
            }

            if (firstMask != 0) {
                auto firstBit = [](WordType m) -> uint32_t {
                    if constexpr (sizeof(WordType) == 4) {
                        return static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                    } else {
                        return static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                    }
                };
                auto clearSlot = [&](size_t wIdx, uint32_t bitPos) -> bool {
                    const uint32_t tagIdx = bitPos / bitsPerTag;
                    const uint32_t shift = tagIdx * bitsPerTag;
                    const WordType clearMask = ~(static_cast<WordType>(fpMask) << shift);
                    const WordType old = bucket.word(wIdx).fetchAnd(clearMask);
                    return static_cast<TagType>((old >> shift) & fpMask) == tag;
                };

                const uint32_t bit0 = firstBit(firstMask);
                if (clearSlot(firstWord, bit0)) {
                    return true;
                }
                // Rare duplicate-fp race on the exact same slot: re-check remaining matching words.
                uint32_t remWords = matchWordBits;
                while (remWords != 0u) {
                    const size_t w = static_cast<size_t>(__ffs(remWords) - 1);
                    remWords &= remWords - 1u;
                    WordType cur = bucket.word(w).load(cuda::memory_order_relaxed);
                    WordType rem = Bucket::fpZeroMask(cur ^ replicated);
                    while (rem != 0) {
                        const uint32_t b = firstBit(rem);
                        rem &= ~(WordType(1) << b);
                        if (clearSlot(w, b)) {
                            return true;
                        }
                    }
                }
            }

            if (overflow != nullptr) {
                *overflow = ovFound;
            }
            return false;
        }
#endif
        auto tryWord = [&](size_t currIdx, WordType expected) {
            while (const auto matchMask = Bucket::fpZeroMask(expected ^ replicated)) {
                // Find position of first matching tag
                int bitPos;
                if constexpr (sizeof(WordType) == 4) {
                    bitPos = __ffs(static_cast<int>(matchMask)) - 1;
                } else {
                    bitPos = __ffsll(static_cast<long long>(matchMask)) - 1;
                }
                size_t tagIdx = bitPos / bitsPerTag;

                auto desired = bucket.replaceTag(expected, tagIdx, EMPTY);

#ifdef CUCKOO_FILTER_COUNT_DELETE_CAS
                d_deleteCasAttempts->fetch_add(1, cuda::memory_order_relaxed);
#endif
                bool casSuccess = bucket.word(currIdx).compare_exchange_weak(
                    expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed
                );
#ifdef CUCKOO_FILTER_COUNT_DELETE_CAS
                if (!casSuccess) {
                    d_deleteCasFailures->fetch_add(1, cuda::memory_order_relaxed);
                }
#endif
                if (casSuccess) {
                    return true;
                }
                // CAS failed, retry with updated expected value
            }
            return false;
        };
        return scanBucket(bucket, startWord, replicated, tryWord, tag, overflow);
    }

    /**
     * @brief Attempts to insert a tag into a specific bucket.
     *
     * Scans the bucket for an empty slot and attempts to atomically place the tag.
     *
     * @param bucketIdx Index of the bucket.
     * @param tag Tag to insert.
     * @return true if insertion succeeded, false if the bucket is full.
     */
    __device__ bool tryInsertAtBucket(size_t bucketIdx, TagType tag) {
        Bucket& bucket = d_buckets[bucketIdx];
        const uint32_t startIdx = tag & (bucketSize - 1);
        const size_t startWord = startIdx / Bucket::tagsPerWord;

        using WordType = typename Bucket::WordType;
        auto tryWord = [&](size_t idx, WordType expected) {
            while (const WordType zeros = Bucket::fpZeroMask(expected)) {
                int bitPos;
                if constexpr (sizeof(WordType) == 4) {
                    bitPos = __ffs(static_cast<int>(zeros)) - 1;
                } else {
                    bitPos = __ffsll(static_cast<long long>(zeros)) - 1;
                }
                const auto desired = bucket.replaceTag(expected, bitPos / bitsPerTag, tag);
                if (bucket.word(idx).compare_exchange_strong(
                        expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed
                    )) {
                    return true;
                }
            }
            return false;
        };

        return scanBucket(bucket, startWord, WordType{0}, tryWord);
    }

    /// Records in `bucketIdx` that a tag with fingerprint `fp` lives in its other bucket.
    __device__ void markOverflow(size_t bucketIdx, TagType fp) {
        d_buckets[bucketIdx].word(Bucket::overflowWord(fp)).fetchOr(Bucket::overflowBit(fp));
    }

    /**
     * @brief Inserts a fingerprint into the filter by evicting existing fingerprints. The
     * thread first picks a pseudo-random target to replace with the new fingerprint. Then it
     * tries to insert the evicted fingerprint into its alternate bucket. This process is
     * repeated until either a fingerprint is inserted into an empty slot or the maximum number
     * of evictions is reached.
     *
     * @param fp Fingerprint to insert
     * @param startBucket Index of the bucket to start the search from
     * @param evictionAttempts Optional pointer to a counter for eviction attempts
     * @return true if the insertion was successful, false otherwise
     */
    __device__ bool
    insertWithEvictionDFS(TagType fp, size_t startBucket, uint32_t* evictionAttempts = nullptr) {
        TagType currentFp = fp;
        size_t currentBucket = startBucket;

        for (size_t evictions = 0; evictions < maxEvictions; ++evictions) {
            auto evictSlot = (currentFp + (evictions + 1) * 0x9E3779B1UL) & (bucketSize - 1);

            size_t evictWord = evictSlot / Bucket::tagsPerWord;
            size_t evictTagIdx = evictSlot & (Bucket::tagsPerWord - 1);

            Bucket& bucket = d_buckets[currentBucket];
            auto expected = bucket.word(evictWord).load(cuda::memory_order_relaxed);
            typename Bucket::WordType desired;
            TagType evictedFp;

            do {
                evictedFp = bucket.extractTag(expected, evictTagIdx);
                desired = bucket.replaceTag(expected, evictTagIdx, currentFp);
            } while (!bucket.word(evictWord).compare_exchange_strong(
                expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed
            ));

#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
            d_numEvictions->fetch_add(1, cuda::memory_order_relaxed);
            if (evictionAttempts != nullptr) {
                (*evictionAttempts)++;
            }
#endif

            if (evictedFp != EMPTY) {
                if constexpr (AltBucketPolicy::usesChoiceBit) {
                    if (AltBucketPolicy::getChoiceBit(evictedFp) == 0) {
                        markOverflow(currentBucket, evictedFp);
                    }
                } else {
                    markOverflow(currentBucket, evictedFp);
                }
            }
            auto [altBucket, newFp] =
                getAlternateBucketWithNewFp(currentBucket, evictedFp, numBuckets);
            currentBucket = altBucket;
            currentFp = newFp;

            if (tryInsertAtBucket(currentBucket, currentFp)) {
                return true;
            }
        }
        return false;
    }

    /**
     * @brief Inserts a fingerprint using repeated shallow breadth-first attempts.
     *
     * Each round scans a handful of candidate eviction slots in the current bucket for one whose
     * alternate bucket has a free slot. The thread swaps itself into that slot and then places the
     * evicted tag, which it now holds, in the alternate bucket. If no candidate qualifies, it
     * evicts the last scanned slot. Either way, an evicted tag that cannot be placed continues the
     * chain from its alternate bucket. Tags only ever move by swap, so concurrent chains cannot
     * leave duplicate copies. This repeats until insertion succeeds or maxEvictions is reached.
     *
     * @param fp Fingerprint to insert
     * @param evictionAttempts Optional pointer to a counter for eviction attempts
     * @param startBucket Index of the bucket to start the search from
     * @return true if the insertion was successful, false otherwise
     */
    __device__ bool
    insertWithEvictionBFS(TagType fp, size_t startBucket, uint32_t* evictionAttempts = nullptr) {
        constexpr size_t numCandidates = std::max(1UL, bucketSize / 2);

        TagType currentFp = fp;
        size_t currentBucket = startBucket;

        size_t evictions = 0;
        while (evictions < maxEvictions) {
            Bucket& bucket = d_buckets[currentBucket];
            size_t evictWord = 0;
            size_t evictTagIdx = 0;
            bool lookahead = false;

            for (size_t i = 0; i < numCandidates && !lookahead; ++i) {
                size_t evictSlot = (currentFp + i * 0x9E3779B1UL + (evictions + 1) * 0x85EBCA77) &
                                   (bucketSize - 1);
                evictWord = evictSlot / Bucket::tagsPerWord;
                evictTagIdx = evictSlot & (Bucket::tagsPerWord - 1);

                auto packed = bucket.word(evictWord).load(cuda::memory_order_relaxed);
                TagType candidateFp = bucket.extractTag(packed, evictTagIdx);

                if (candidateFp == EMPTY) {
                    if (tryInsertAtBucket(currentBucket, currentFp)) {
                        return true;
                    }
                    continue;
                }

                auto [altBucket, altFp] =
                    getAlternateBucketWithNewFp(currentBucket, candidateFp, numBuckets);
                using WordType = typename Bucket::WordType;
                lookahead =
                    scanBucket(d_buckets[altBucket], 0, WordType{0}, [](size_t, WordType word) {
                        return Bucket::fpZeroMask(word) != 0;
                    });
            }

            // Swap our tag into the chosen slot; the displaced tag is now held by this thread.
            auto expected = bucket.word(evictWord).load(cuda::memory_order_relaxed);
            typename Bucket::WordType desired;
            TagType evictedFp;

            do {
                evictedFp = bucket.extractTag(expected, evictTagIdx);
                desired = bucket.replaceTag(expected, evictTagIdx, currentFp);
            } while (!bucket.word(evictWord).compare_exchange_strong(
                expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed
            ));

            if (evictedFp == EMPTY) {
                return true;
            }

#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
            d_numEvictions->fetch_add(1, cuda::memory_order_relaxed);
            if (evictionAttempts != nullptr) {
                (*evictionAttempts)++;
            }
#endif

            evictions++;
            if constexpr (AltBucketPolicy::usesChoiceBit) {
                if (AltBucketPolicy::getChoiceBit(evictedFp) == 0) {
                    markOverflow(currentBucket, evictedFp);
                }
            } else {
                markOverflow(currentBucket, evictedFp);
            }
            auto [altBucket, altFp] =
                getAlternateBucketWithNewFp(currentBucket, evictedFp, numBuckets);
            if (tryInsertAtBucket(altBucket, altFp)) {
                return true;
            }
            currentBucket = altBucket;
            currentFp = altFp;
        }

        return false;
    }

    /// Fast read-only check for whether a bucket currently has any empty slot.
    __device__ __forceinline__ bool bucketHasEmptySlot(size_t bucketIdx) const {
        using WordType = typename Bucket::WordType;
        const Bucket& bucket = d_buckets[bucketIdx];
#if __CUDA_ARCH__ >= 1000 && !defined(CUCKOO_FILTER_DISABLE_256BIT_LOADS)
        if constexpr (sizeof(Bucket) == 32 && sizeof(WordType) == 8) {
            WordType w[4];
            asm volatile("ld.relaxed.gpu.global.v4.b64 {%0, %1, %2, %3}, [%4];"
                         : "=l"(w[0]), "=l"(w[1]), "=l"(w[2]), "=l"(w[3])
                         : "l"(&bucket.packedTags[0]));
            return Bucket::checkWords(w, WordType{0});
        }
#endif
        if constexpr (sizeof(Bucket) == 32 && sizeof(WordType) == 8) {
            WordType w[4];
            asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];"
                         : "=l"(w[0]), "=l"(w[1])
                         : "l"(&bucket.packedTags[0]));
            asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];"
                         : "=l"(w[2]), "=l"(w[3])
                         : "l"(&bucket.packedTags[2]));
            return Bucket::checkWords(w, WordType{0});
        }
        for (size_t i = 0; i < Bucket::wordCount; ++i) {
            const WordType v = const_cast<Bucket&>(bucket).word(i).load(cuda::memory_order_relaxed);
            if (Bucket::fpZeroMask(v) != 0) {
                return true;
            }
        }
        return false;
    }

    /**
     * @brief 16-lane half-warp cooperative BFS eviction for bucketSize == 16.
     *
     * All 16 lanes in the half-warp inspect all 16 slots of `currentBucket` and their alternate
     * buckets in parallel, doubling the BFS branching factor (8 -> 16) and eliminating warp tail
     * divergence. Only lane 0 of the half-warp mutates memory via CAS swap.
     */
    __device__ bool insertWithEvictionBFSCoop16(
        TagType fp,
        size_t startBucket,
        uint32_t lane16,
        uint32_t halfMask,
        uint32_t halfShift
    ) {
        static_assert(bucketSize == 16, "insertWithEvictionBFSCoop16 requires bucketSize == 16");
        using WordType = typename Bucket::WordType;

        TagType currentFp = fp;
        size_t currentBucket = startBucket;

        for (size_t evictions = 0; evictions < maxEvictions; ++evictions) {
            Bucket& bucket = d_buckets[currentBucket];
            const size_t myWordIdx = lane16 / Bucket::tagsPerWord;
            const size_t myTagIdx = lane16 & (Bucket::tagsPerWord - 1);

            const WordType packed = bucket.word(myWordIdx).load(cuda::memory_order_relaxed);
            const TagType candidateFp = bucket.extractTag(packed, myTagIdx);

            const uint32_t emptyBits =
                __ballot_sync(halfMask, candidateFp == EMPTY) >> halfShift;
            if (emptyBits != 0) {
                int inserted = 0;
                if (lane16 == 0) {
                    inserted = tryInsertAtBucket(currentBucket, currentFp) ? 1 : 0;
                }
                if (__shfl_sync(halfMask, inserted, halfShift)) {
                    return true;
                }
            }

            bool hasRoom = false;
            if (candidateFp != EMPTY) {
                auto [altBucket, altFp] =
                    getAlternateBucketWithNewFp(currentBucket, candidateFp, numBuckets);
                hasRoom = bucketHasEmptySlot(altBucket);
            }
            const uint32_t roomBits = (__ballot_sync(halfMask, hasRoom) >> halfShift) & 0xffffu;

            uint32_t victimSlot;
            if (roomBits != 0) {
                const uint32_t rot = (static_cast<uint32_t>(currentFp) + evictions) & 15u;
                const uint32_t rotated = ((roomBits | (roomBits << 16)) >> rot) & 0xffffu;
                victimSlot = (rot + static_cast<uint32_t>(__ffs(rotated) - 1)) & 15u;
            } else {
                victimSlot =
                    (static_cast<uint32_t>(currentFp) + (evictions + 1) * 0x9E3779B1u) & 15u;
            }

            int done = 0;
            size_t nextBucket = 0;
            uint32_t nextFpU32 = 0;
            if (lane16 == 0) {
                const size_t evictWord = victimSlot / Bucket::tagsPerWord;
                const size_t evictTagIdx = victimSlot & (Bucket::tagsPerWord - 1);
                WordType expected = bucket.word(evictWord).load(cuda::memory_order_relaxed);
                WordType desired;
                TagType evictedFp;
                do {
                    evictedFp = bucket.extractTag(expected, evictTagIdx);
                    desired = bucket.replaceTag(expected, evictTagIdx, currentFp);
                } while (!bucket.word(evictWord).compare_exchange_strong(
                    expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed
                ));

                if (evictedFp == EMPTY) {
                    done = 1;
                } else {
#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
                    d_numEvictions->fetch_add(1, cuda::memory_order_relaxed);
#endif
                    if constexpr (AltBucketPolicy::usesChoiceBit) {
                        if (AltBucketPolicy::getChoiceBit(evictedFp) == 0) {
                            markOverflow(currentBucket, evictedFp);
                        }
                    } else {
                        markOverflow(currentBucket, evictedFp);
                    }
                    auto [altBucket, altFp] =
                        getAlternateBucketWithNewFp(currentBucket, evictedFp, numBuckets);
                    if (tryInsertAtBucket(altBucket, altFp)) {
                        done = 1;
                    } else {
                        nextBucket = altBucket;
                        nextFpU32 = static_cast<uint32_t>(altFp);
                    }
                }
            }

            if (__shfl_sync(halfMask, done, halfShift)) {
                return true;
            }
            currentBucket = __shfl_sync(halfMask, nextBucket, halfShift);
            currentFp = static_cast<TagType>(__shfl_sync(halfMask, nextFpU32, halfShift));
        }

        return false;
    }

    /**
     * @brief Inserts a single key into the filter.
     *
     * Computes candidate buckets and attempts insertion, performing eviction if necessary.
     *
     * @param key The key to insert.
     * @param evictionAttempts Optional pointer to a counter for eviction attempts
     * @return true if insertion succeeded, false if the filter is too full (max evictions
     * reached).
     */
    __device__ bool insert(const T& key, uint32_t* evictionAttempts = nullptr) {
        auto [i1, fp1] = getPrimaryBucketAndFP(key, numBuckets);
        if (tryInsertAtBucket(i1, fp1)) {
            return true;
        }
        auto [i2, fp2] = getAlternateBucketWithNewFp(i1, fp1, numBuckets);
        return insertOutsidePrimary(i1, i2, fp1, fp2, evictionAttempts);
    }

    /**
     * @brief Inserts a fingerprint given both candidate buckets, evicting if necessary.
     *
     * fp1 is the fingerprint for bucket i1 and fp2 for bucket i2 (equal for non-choice-bit
     * policies).
     */
    __device__ bool insertCandidates(
        size_t i1,
        size_t i2,
        TagType fp1,
        TagType fp2,
        uint32_t* evictionAttempts = nullptr
    ) {
        return tryInsertAtBucket(i1, fp1) ||
               insertOutsidePrimary(i1, i2, fp1, fp2, evictionAttempts);
    }

    /**
     * @brief The rest of `insertCandidates` once bucket i1 had no room: place the fingerprint in
     * i2, evicting if necessary.
     */
    __device__ bool insertOutsidePrimary(
        size_t i1,
        size_t i2,
        TagType fp1,
        TagType fp2,
        uint32_t* evictionAttempts = nullptr
    ) {
        // Whichever way the key ends up outside i1, lookups must learn to check i2.
        markOverflow(i1, fp1);
        return tryInsertAtBucket(i2, fp2) || insertByEviction(i1, i2, fp1, fp2, evictionAttempts);
    }

    /// The last resort of `insertOutsidePrimary`, once neither bucket had room.
    __device__ bool insertByEviction(
        size_t i1,
        size_t i2,
        TagType fp1,
        TagType fp2,
        uint32_t* evictionAttempts = nullptr
    ) {
        // For eviction, use correct fingerprint for the starting bucket
        auto startBucket = (fp1 & 1) == 0 ? i1 : i2;
        TagType evictFp;

        if constexpr (AltBucketPolicy::usesChoiceBit) {
            evictFp = (fp1 & 1) == 0 ? fp1 : fp2;
        } else {
            evictFp = fp1;
        }

        if constexpr (Config::evictionPolicy == EvictionPolicy::BFS) {
            return insertWithEvictionBFS(evictFp, startBucket, evictionAttempts);
        } else if constexpr (Config::evictionPolicy == EvictionPolicy::DFS) {
            return insertWithEvictionDFS(evictFp, startBucket, evictionAttempts);
        } else {
            static_assert(
                Config::evictionPolicy == EvictionPolicy::DFS ||
                    Config::evictionPolicy == EvictionPolicy::BFS,
                "Unhandled eviction policy"
            );
        }
    }

    /**
     * @brief Checks if a key exists in the filter.
     *
     * @param key The key to check.
     * @return true if the key is found, false otherwise.
     */
    __device__ bool contains(const T& key) const {
        auto [i1, fp1] = getPrimaryBucketAndFP(key, numBuckets);

        bool overflow = false;
        if (d_buckets[i1].contains(fp1, &overflow)) {
            return true;
        }
        if (!overflow) {
            return false;
        }
        auto [i2, fp2] = getAlternateBucketWithNewFp(i1, fp1, numBuckets);
        return d_buckets[i2].contains(fp2);
    }

    /**
     * @brief Removes a key from the filter.
     *
     * @param key The key to remove.
     * @return true if the key was found and removed, false otherwise.
     */
    __device__ bool remove(const T& key) {
        auto [i1, fp1] = getPrimaryBucketAndFP(key, numBuckets);

        bool overflow = false;
        if (tryRemoveAtBucket(i1, fp1, &overflow)) {
            return true;
        }
        if (!overflow) {
            return false;
        }
        auto [i2, fp2] = getAlternateBucketWithNewFp(i1, fp1, numBuckets);
        return tryRemoveAtBucket(i2, fp2);
    }
};

namespace detail {

// Without a bound the inlined eviction code takes 54 registers, which leaves room for only four
// 256-thread blocks of the six that fill a 1536-thread SM.
template <typename Config>
__global__ void __launch_bounds__(Config::blockSize, 1536 / Config::blockSize) insertKernel(
    const typename Config::KeyType* keys,
    bool* output,
    size_t n,
    Filter<Config>* filter,
    uint32_t* evictionAttempts
) {
    using BlockReduce = cub::BlockReduce<int32_t, Config::blockSize>;
    __shared__ typename BlockReduce::TempStorage tempStorage;

    auto idx = globalThreadId();

    int32_t success = 0;

    if (idx < n) {
        uint32_t threadEvictions = 0;
        success = filter->insert(keys[idx], &threadEvictions);

        if (output != nullptr) {
            output[idx] = success;
        }

        if (evictionAttempts != nullptr) {
            evictionAttempts[idx] = threadEvictions;
        }
    }

    int32_t blockSuccessSum = BlockReduce(tempStorage).Sum(success);
    __syncthreads();

    if (threadIdx.x == 0) {
        if (blockSuccessSum > 0) {
            filter->d_numOccupied->fetch_add(blockSuccessSum, cuda::memory_order_relaxed);
        }
    }
}

template <typename Config>
__global__ void containsKernel(
    const typename Config::KeyType* keys,
    bool* output,
    size_t n,
    Filter<Config>* filter
) {
    auto idx = globalThreadId();

    if (idx < n) {
        output[idx] = filter->contains(keys[idx]);
    }
}

template <typename Config>
__global__ void
deleteKernel(const typename Config::KeyType* keys, bool* output, size_t n, Filter<Config>* filter) {
    using BlockReduce = cub::BlockReduce<int32_t, Config::blockSize>;
    __shared__ typename BlockReduce::TempStorage tempStorage;

    auto idx = globalThreadId();

    int32_t success = 0;
    if (idx < n) {
        success = filter->remove(keys[idx]);

        if (output != nullptr) {
            output[idx] = success;
        }
    }

    int32_t blockSum = BlockReduce(tempStorage).Sum(success);

    if (threadIdx.x == 0 && blockSum > 0) {
        filter->d_numOccupied->fetch_sub(blockSum, cuda::memory_order_relaxed);
    }
}

template <typename Config>
__global__ void computePackedTagsKernel(
    const typename Config::KeyType* keys,
    typename Filter<Config>::PackedTagType* packedTags,
    size_t n,
    size_t numBuckets
) {
    size_t idx = globalThreadId();

    if (idx >= n) {
        return;
    }

    using FilterType = Filter<Config>;
    using PackedTagType = typename FilterType::PackedTagType;
    constexpr size_t bitsPerTag = Config::bitsPerTag;

    typename Config::KeyType key = keys[idx];
    auto [i1, fp1] = FilterType::getPrimaryBucketAndFP(key, numBuckets);

    packedTags[idx] =
        (static_cast<PackedTagType>(i1) << bitsPerTag) | static_cast<PackedTagType>(fp1);
}

template <typename Config>
__global__ void insertKernelSorted(
    const typename Filter<Config>::PackedTagType* packedTags,
    bool* output,
    size_t n,
    Filter<Config>* filter,
    uint32_t* evictionAttempts
) {
    using BlockReduce = cub::BlockReduce<int, Config::blockSize>;
    __shared__ typename BlockReduce::TempStorage tempStorage;

    size_t idx = globalThreadId();

    using FilterType = Filter<Config>;
    using TagType = typename FilterType::TagType;
    using PackedTagType = typename FilterType::PackedTagType;

    constexpr size_t bitsPerTag = Config::bitsPerTag;
    constexpr TagType fpMask = (1ULL << bitsPerTag) - 1;

    int32_t success = 0;
    uint32_t threadEvictions = 0;
    if (idx < n) {
        PackedTagType packedTag = packedTags[idx];
        size_t primaryBucket = packedTag >> bitsPerTag;
        auto fp = static_cast<TagType>(packedTag & fpMask);

        auto [i2, fp2] =
            FilterType::getAlternateBucketWithNewFp(primaryBucket, fp, filter->numBuckets);
        success = filter->insertCandidates(primaryBucket, i2, fp, fp2, &threadEvictions);

        if (output != nullptr) {
            output[idx] = success;
        }

        if (evictionAttempts != nullptr) {
            evictionAttempts[idx] = threadEvictions;
        }
    }

    int32_t blockSum = BlockReduce(tempStorage).Sum(success);

    if (threadIdx.x == 0 && blockSum > 0) {
        filter->d_numOccupied->fetch_add(blockSum, cuda::memory_order_relaxed);
    }
}

// Bins are sized by the launch's region count and each key's region and rank share a register;
// Sub-warp per-bin flushing keeps SMEM compact so even 1024-region launches fit 3 blocks/SM.
template <typename Config, bool HighBins>
__global__ void __launch_bounds__(Config::blockSize, 768 / Config::blockSize)
regionScatterKernel(
    const typename Config::KeyType* keys,
    size_t n,
    size_t numBuckets,
    RegionLayout layout,
    uint32_t* regionCounts,
    typename Filter<Config>::RegionTagType* tags,
    KeyPlacement placement,
    uint32_t* overflow
) {
    using KeyType = typename Config::KeyType;
    using RegionTagType = typename Filter<Config>::RegionTagType;
    constexpr uint32_t blockSize = Config::blockSize;
    constexpr uint32_t tileSize = blockSize * partitionItemsPerThread;
    constexpr uint32_t binsPerThread = (maxRegions + blockSize - 1) / blockSize;
    constexpr uint32_t noSlot = UINT32_MAX;
    using BlockScan = cub::BlockScan<uint32_t, blockSize>;

    // binCount, binStart and regionBase, numRegions entries each.
    extern __shared__ uint32_t binShared[];
    const uint32_t numRegions = layout.numRegions;
    uint32_t* const binCount = binShared;
    uint32_t* const binStart = binShared + numRegions;
    uint32_t* const regionBase = binShared + 2 * numRegions;
    __shared__ RegionTagType staged[tileSize];
    __shared__ typename BlockScan::TempStorage scanStorage;

    static_assert(tileSize <= 1u << 16, "ranks share a register with the region");
    static_assert(partitionItemsPerThread % 2 == 0, "vectorized loads require even items/thread");
    for (uint32_t b = threadIdx.x; b < numRegions; b += blockSize) {
        binCount[b] = 0;
    }
    __syncthreads();

    // Rank every key within its region for this tile, using 128-bit coalesced key loads when
    // full-tile aligned (8-byte keys: 2 per ulonglong2).
    const size_t base = static_cast<size_t>(blockIdx.x) * tileSize;
    const size_t localMask = (size_t{1} << layout.localBits) - 1;
    const bool fullTileVec = (base + tileSize <= n) && (sizeof(KeyType) == 8) &&
                             ((reinterpret_cast<uintptr_t>(keys) & 15u) == 0u);
    RegionTagType tag[partitionItemsPerThread];
    // Region in the high half, rank within the tile's run in the low half.
    uint32_t binRank[partitionItemsPerThread];
    if (fullTileVec) {
        const auto* const vKeys = reinterpret_cast<const ulonglong2*>(keys + base);
        _Pragma("unroll")
        for (uint32_t p = 0; p < partitionItemsPerThread / 2; ++p) {
            const ulonglong2 kv = vKeys[p * blockSize + threadIdx.x];
            const KeyType k0 = static_cast<KeyType>(kv.x);
            const KeyType k1 = static_cast<KeyType>(kv.y);

            auto [i1_0, fp1_0] = Filter<Config>::getPrimaryBucketAndFP(k0, numBuckets);
            tag[2 * p] = (static_cast<RegionTagType>(i1_0 & localMask) << Config::bitsPerTag) |
                         static_cast<RegionTagType>(fp1_0);
            const auto b0 = static_cast<uint32_t>(i1_0 >> layout.localBits);
            binRank[2 * p] = (b0 << 16) | atomicAdd(&binCount[b0], 1u);

            auto [i1_1, fp1_1] = Filter<Config>::getPrimaryBucketAndFP(k1, numBuckets);
            tag[2 * p + 1] = (static_cast<RegionTagType>(i1_1 & localMask) << Config::bitsPerTag) |
                             static_cast<RegionTagType>(fp1_1);
            const auto b1 = static_cast<uint32_t>(i1_1 >> layout.localBits);
            binRank[2 * p + 1] = (b1 << 16) | atomicAdd(&binCount[b1], 1u);
        }
    } else {
        _Pragma("unroll")
        for (uint32_t k = 0; k < partitionItemsPerThread; ++k) {
            const size_t i = base + k * blockSize + threadIdx.x;
            if (i < n) {
                auto [i1, fp1] = Filter<Config>::getPrimaryBucketAndFP(keys[i], numBuckets);
                tag[k] = (static_cast<RegionTagType>(i1 & localMask) << Config::bitsPerTag) |
                         static_cast<RegionTagType>(fp1);
                const auto b = static_cast<uint32_t>(i1 >> layout.localBits);
                binRank[k] = (b << 16) | atomicAdd(&binCount[b], 1u);
            }
        }
    }
    __syncthreads();

    uint32_t counts[binsPerThread];
    _Pragma("unroll")
    for (uint32_t j = 0; j < binsPerThread; ++j) {
        const uint32_t b = threadIdx.x * binsPerThread + j;
        counts[j] = b < numRegions ? binCount[b] : 0;
    }
    BlockScan(scanStorage).ExclusiveSum(counts, counts);
    _Pragma("unroll")
    for (uint32_t j = 0; j < binsPerThread; ++j) {
        const uint32_t b = threadIdx.x * binsPerThread + j;
        if (b < numRegions) {
            binStart[b] = counts[j];
        }
    }

    // Claim this tile's share of each region.
    const uint32_t rankBits = runRankBits(numRegions);
    for (uint32_t b = threadIdx.x; b < numRegions; b += blockSize) {
        const uint32_t count = binCount[b];
        uint32_t slot = noSlot;
        if (count > 0) {
            const uint32_t offset = atomicAdd(&regionCounts[b], count);
            const bool rankFits = placement.keyRun == nullptr || count <= (1u << rankBits);
            if (offset + count <= layout.capacity && rankFits) {
                slot = b * layout.capacity + offset;
            } else {
                atomicOr(overflow, 1u);
            }
        }
        regionBase[b] = slot;
        if (placement.keyRun != nullptr) {
            placement.runSlot[static_cast<size_t>(blockIdx.x) * numRegions + b] = slot;
        }
    }
    __syncthreads();

    // Stage the tile grouped by region; write paired 16-bit keyRun entries as 32-bit stores when
    // full-tile aligned.
    if (fullTileVec) {
        const bool vecKeyRun =
            (placement.keyRun != nullptr) &&
            ((reinterpret_cast<uintptr_t>(placement.keyRun) & 3u) == 0u);
        uint32_t* const vKeyRun =
            vecKeyRun ? reinterpret_cast<uint32_t*>(placement.keyRun + base) : nullptr;
        _Pragma("unroll")
        for (uint32_t p = 0; p < partitionItemsPerThread / 2; ++p) {
            const uint32_t b0 = binRank[2 * p] >> 16;
            const uint32_t r0 = binRank[2 * p] & 0xffffu;
            staged[binStart[b0] + r0] = tag[2 * p];

            const uint32_t b1 = binRank[2 * p + 1] >> 16;
            const uint32_t r1 = binRank[2 * p + 1] & 0xffffu;
            staged[binStart[b1] + r1] = tag[2 * p + 1];

            if (placement.keyRun != nullptr) {
                const uint32_t code0 = (b0 << rankBits) | r0;
                const uint32_t code1 = (b1 << rankBits) | r1;
                if (vecKeyRun) {
                    vKeyRun[p * blockSize + threadIdx.x] = code0 | (code1 << 16);
                } else {
                    const size_t i0 = base + (p * blockSize + threadIdx.x) * 2;
                    placement.keyRun[i0] = static_cast<uint16_t>(code0);
                    placement.keyRun[i0 + 1] = static_cast<uint16_t>(code1);
                }
            }
        }
    } else {
        _Pragma("unroll")
        for (uint32_t k = 0; k < partitionItemsPerThread; ++k) {
            const size_t i = base + k * blockSize + threadIdx.x;
            if (i < n) {
                const uint32_t b = binRank[k] >> 16;
                const uint32_t r = binRank[k] & 0xffffu;
                staged[binStart[b] + r] = tag[k];
                if (placement.keyRun != nullptr) {
                    placement.keyRun[i] = static_cast<uint16_t>((b << rankBits) | r);
                }
            }
        }
    }
    __syncthreads();

    // Flush each region's contiguous run with a dedicated sub-warp so every global store burst
    // targets a single region without needing a stagedBin array.
    if constexpr (HighBins) {
        // 1024 bins (~4 items/bin): 4 lanes per bin (64 bins in parallel per block).
        const uint32_t subId = threadIdx.x >> 2;
        const uint32_t subLane = threadIdx.x & 3u;
        constexpr uint32_t groupsPerBlock = blockSize >> 2;
        for (uint32_t b = subId; b < numRegions; b += groupsPerBlock) {
            const uint32_t dst = regionBase[b];
            if (dst != noSlot) {
                const uint32_t start = binStart[b];
                const uint32_t cnt = binCount[b];
                for (uint32_t r = subLane; r < cnt; r += 4u) {
                    tags[dst + r] = staged[start + r];
                }
            }
        }
    } else {
        // <=512 bins (~8-16 items/bin): 8 lanes per bin (32 B = 1 exact L2 sector per burst).
        const uint32_t subId = threadIdx.x >> 3;
        const uint32_t subLane = threadIdx.x & 7u;
        constexpr uint32_t groupsPerBlock = blockSize >> 3;
        for (uint32_t b = subId; b < numRegions; b += groupsPerBlock) {
            const uint32_t dst = regionBase[b];
            if (dst != noSlot) {
                const uint32_t start = binStart[b];
                const uint32_t cnt = binCount[b];
                for (uint32_t r = subLane; r < cnt; r += 8u) {
                    tags[dst + r] = staged[start + r];
                }
            }
        }
    }
}

template <typename Config, RegionOp Op>
__global__ void __launch_bounds__(sortedThreads, sortedBlocksPerSm) regionSortedKernel(
    const typename Filter<Config>::RegionTagType* tags,
    const uint32_t* regionCounts,
    RegionLayout layout,
    uint32_t* results,
    Filter<Config>* filter
) {
    using FilterType = Filter<Config>;
    using RegionTagType = typename FilterType::RegionTagType;
    using TagType = typename FilterType::TagType;
    using BlockScan = cub::BlockScan<uint32_t, sortedThreads, cub::BLOCK_SCAN_WARP_SCANS>;
    using BlockReduce = cub::BlockReduce<int32_t, sortedThreads>;
    constexpr uint32_t threads = sortedThreads;
    constexpr uint32_t chunk = sortedChunk<RegionTagType>;
    constexpr uint32_t items = chunk / threads;

    // Lanes of a warp whose buckets share a 128-byte line share one L2 request, so the chunk is
    // counting-sorted by local bucket before it is visited. A chunk is a large share of its
    // region, so a warp's 32 sorted entries span few lines.
    extern __shared__ uint4 sharedRaw[];
    auto* sorted = reinterpret_cast<RegionTagType*>(sharedRaw);
    auto* hits = reinterpret_cast<uint32_t*>(sorted + chunk);
    __shared__ uint32_t binStart[threads];
    __shared__ union {
        typename BlockScan::TempStorage scan;
        typename BlockReduce::TempStorage reduce;
    } storage;

    // A region overflowed: the whole batch goes through the unpartitioned path instead.
    if (regionCounts[layout.numRegions] != 0) {
        return;
    }
    const uint32_t chunksPerRegion = SDIV(layout.capacity, chunk);
    const uint32_t region = blockIdx.x / chunksPerRegion;
    const uint32_t first = (blockIdx.x % chunksPerRegion) * chunk;
    const uint32_t count = min(regionCounts[region], layout.capacity);
    if (first >= count) {
        return;
    }
    const uint32_t valid = min(count - first, chunk);
    // Region capacity is a multiple of 32, so the chunk starts on a bitmap word.
    const size_t base = static_cast<size_t>(region) * layout.capacity + first;
    // One bin per thread.
    constexpr uint32_t binBits = std::bit_width(threads) - 1;
    static_assert(threads == 1u << binBits, "thread count must be a power of two");
    const uint32_t binShift = layout.localBits > binBits ? layout.localBits - binBits : 0;
    auto binOf = [&](RegionTagType tag) {
        return static_cast<uint32_t>(tag >> Config::bitsPerTag) >> binShift;
    };

    // The region's chunks run at about the same time, and each touches lines all over the
    // region. Each block prefetches its share of the region into L2 so the DRAM fetches overlap
    // the sort below and the lookups hit L2.
    {
        using Bucket = typename FilterType::Bucket;
        constexpr size_t lineBytes = 128;
        const size_t regionLines =
            ((size_t{1} << layout.localBits) * sizeof(Bucket) + lineBytes - 1) / lineBytes;
        const size_t share = SDIV(regionLines, SDIV(count, chunk));
        const size_t line = (first / chunk) * share + threadIdx.x;
        const auto* regionStart = reinterpret_cast<const char*>(
            filter->d_buckets + (static_cast<size_t>(region) << layout.localBits)
        );
        for (size_t l = line; l < min(regionLines, (first / chunk + 1) * share); l += threads) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(regionStart + l * lineBytes));
        }
    }

    binStart[threadIdx.x] = 0;
    __syncthreads();
    RegionTagType tag[items];
    // Sorted positions stay live until the results are un-permuted; two 16-bit positions per
    // register leave room for larger chunks without spilling.
    static_assert(chunk <= 1u << 16, "sorted positions are 16-bit");
    uint32_t packedPos[(items + 1) / 2] = {};
    auto posOf = [&](uint32_t k) { return (packedPos[k / 2] >> (16 * (k % 2))) & 0xffffu; };
    const bool fullVecSort =
        (sizeof(RegionTagType) == 4) && ((items % 4u) == 0u) && (valid == chunk) &&
        ((reinterpret_cast<uintptr_t>(tags + base) & 15u) == 0u);
    if (fullVecSort) {
        const auto* const vTags = reinterpret_cast<const uint4*>(tags + base);
        _Pragma("unroll")
        for (uint32_t v = 0; v < items / 4u; ++v) {
            const uint4 q = vTags[v * threads + threadIdx.x];
            tag[v * 4u + 0u] = static_cast<RegionTagType>(q.x);
            tag[v * 4u + 1u] = static_cast<RegionTagType>(q.y);
            tag[v * 4u + 2u] = static_cast<RegionTagType>(q.z);
            tag[v * 4u + 3u] = static_cast<RegionTagType>(q.w);
            _Pragma("unroll")
            for (uint32_t s = 0; s < 4u; ++s) {
                const uint32_t k = v * 4u + s;
                packedPos[k / 2] |= atomicAdd(&binStart[binOf(tag[k])], 1u) << (16 * (k % 2));
            }
        }
    } else {
        _Pragma("unroll")
        for (uint32_t k = 0; k < items; ++k) {
            const uint32_t j = k * threads + threadIdx.x;
            if (j < valid) {
                tag[k] = tags[base + j];
                packedPos[k / 2] |= atomicAdd(&binStart[binOf(tag[k])], 1u) << (16 * (k % 2));
            }
        }
    }
    __syncthreads();
    uint32_t start = binStart[threadIdx.x];
    BlockScan(storage.scan).ExclusiveSum(start, start);
    binStart[threadIdx.x] = start;
    __syncthreads();
    _Pragma("unroll")
    for (uint32_t k = 0; k < items; ++k) {
        if (fullVecSort || (k * threads + threadIdx.x < valid)) {
            // The rank within a bin plus the bin's start is below the chunk size, so no carry.
            packedPos[k / 2] += binStart[binOf(tag[k])] << (16 * (k % 2));
            sorted[posOf(k)] = tag[k];
        }
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x / 32;
    const uint32_t lane = threadIdx.x % 32;
    auto* const buckets = filter->d_buckets;
    const size_t numBuckets = filter->numBuckets;
    auto decode = [&](uint32_t p, size_t& i1, TagType& fp1) {
        const RegionTagType entry = sorted[p];
        i1 = (static_cast<size_t>(region) << layout.localBits) |
             static_cast<size_t>(entry >> Config::bitsPerTag);
        fp1 = static_cast<TagType>(entry & FilterType::fpMask);
    };
    // Primary buckets first. Work that also needs the alternate bucket is deferred, so a warp
    // does not wait on one lane's second round trip (or eviction chain) at every step.
    static_assert(items <= 32, "deferred entries are tracked in a 32-bit mask");
    uint32_t deferred = 0;
    int32_t changed = 0;
    for (uint32_t k = 0; k < items; ++k) {
        const uint32_t p = k * threads + threadIdx.x;
        bool success = false;
        if (p < valid) {
            size_t i1;
            TagType fp1;
            decode(p, i1, fp1);
            if constexpr (Op == RegionOp::Insert) {
                success = filter->tryInsertAtBucket(i1, fp1);
                deferred |= uint32_t(!success) << k;
            } else if constexpr (Op == RegionOp::Delete) {
                bool overflow = false;
                success = filter->tryRemoveAtBucket(i1, fp1, &overflow);
                deferred |= uint32_t(!success && overflow) << k;
            } else {
                bool overflow = false;
                success = buckets[i1].contains(fp1, &overflow);
                deferred |= uint32_t(!success && overflow) << k;
            }
            changed += success;
        }
        const uint32_t bits = __ballot_sync(0xffffffffu, success);
        if (lane == 0) {
            hits[p / 32] = bits;
        }
    }
    auto visitAlternate = [&](uint32_t p, bool evict) {
        size_t i1;
        TagType fp1;
        decode(p, i1, fp1);
        auto [i2, fp2] = FilterType::getAlternateBucketWithNewFp(i1, fp1, numBuckets);
        bool success;
        if constexpr (Op == RegionOp::Insert) {
            if (evict) {
                success = filter->insertByEviction(i1, i2, fp1, fp2);
            } else {
                // Whichever way the key ends up outside i1, lookups must learn to check i2.
                filter->markOverflow(i1, fp1);
                success = filter->tryInsertAtBucket(i2, fp2);
            }
        } else if constexpr (Op == RegionOp::Delete) {
            success = filter->tryRemoveAtBucket(i2, fp2);
        } else {
            success = buckets[i2].contains(fp2);
        }
        changed += success;
        if (success) {
            atomicOr(&hits[p / 32], 1u << (p % 32));
        }
    };
    if constexpr (Op == RegionOp::Contains) {
        __syncwarp();
        while (deferred != 0) {
            const uint32_t k = __ffs(deferred) - 1;
            deferred &= deferred - 1;
            visitAlternate(k * threads + threadIdx.x, false);
        }
    } else {
        // Mutations defer more entries, with longer work each (CAS retries, evictions), so they
        // go through a block-wide queue (reusing `binStart`): every thread takes an equal share
        // instead of each warp waiting on its busiest lane.
        static_assert(chunk <= 1u << 16, "queued entries are 16-bit chunk offsets");
        constexpr uint32_t queueSize = threads * sizeof(uint32_t) / sizeof(uint16_t);
        auto* const queue = reinterpret_cast<uint16_t*>(binStart);
        auto drain = [&](bool evict) {
            while (__syncthreads_or(deferred != 0)) {
                uint32_t offset = __popc(deferred);
                uint32_t total;
                BlockScan(storage.scan).ExclusiveSum(offset, offset, total);
                while (deferred != 0 && offset < queueSize) {
                    const uint32_t k = __ffs(deferred) - 1;
                    deferred &= deferred - 1;
                    queue[offset++] = static_cast<uint16_t>(k * threads + threadIdx.x);
                }
                __syncthreads();
                for (uint32_t q = threadIdx.x; q < min(total, queueSize); q += threads) {
                    visitAlternate(queue[q], evict);
                }
            }
        };
        drain(false);
        if constexpr (Op == RegionOp::Insert) {
            // Entries with no room in either bucket evict in a pass of their own, so warps above
            // do not wait on one lane's eviction chain at every step. The last barrier of
            // `drain` made every placement visible in `hits`.
            for (uint32_t k = 0; k < items; ++k) {
                const uint32_t p = k * threads + threadIdx.x;
                deferred |= uint32_t(p < valid && !((hits[p / 32] >> (p % 32)) & 1u)) << k;
            }
            drain(true);
        }
    }
    if constexpr (Op != RegionOp::Contains) {
        __syncthreads();  // storage.scan is reused for the reduction.
        const int32_t blockSum = BlockReduce(storage.reduce).Sum(changed);
        if (threadIdx.x == 0 && blockSum > 0) {
            if constexpr (Op == RegionOp::Insert) {
                filter->d_numOccupied->fetch_add(blockSum, cuda::memory_order_relaxed);
            } else {
                filter->d_numOccupied->fetch_sub(blockSum, cuda::memory_order_relaxed);
            }
        }
    }
    if (results == nullptr) {
        return;
    }
    __syncthreads();

    // Back to slot order. Words past `valid` may belong to the next region, whose capacity can be
    // smaller than a chunk, so they are left alone.
    if (fullVecSort) {
        _Pragma("unroll")
        for (uint32_t v = 0; v < items / 4u; ++v) {
            uint32_t ok4 = 0u;
            _Pragma("unroll")
            for (uint32_t s = 0; s < 4u; ++s) {
                const uint32_t pos = posOf(v * 4u + s);
                if ((hits[pos / 32] >> (pos % 32)) & 1u) {
                    ok4 |= 1u << s;
                }
            }
            uint32_t w32 = ok4 << ((lane & 7u) * 4u);
            w32 |= __shfl_xor_sync(0xffffffffu, w32, 1u);
            w32 |= __shfl_xor_sync(0xffffffffu, w32, 2u);
            w32 |= __shfl_xor_sync(0xffffffffu, w32, 4u);
            if ((lane & 7u) == 0u) {
                results[base / 32 + ((v * threads + threadIdx.x) * 4u) / 32u] = w32;
            }
        }
    } else {
        _Pragma("unroll")
        for (uint32_t k = 0; k < items; ++k) {
            const uint32_t j = k * threads + threadIdx.x;
            const bool success = j < valid && ((hits[posOf(k) / 32] >> (posOf(k) % 32)) & 1u);
            const uint32_t bits = __ballot_sync(0xffffffffu, success);
            if (lane == 0 && j < valid) {
                results[base / 32 + k * (threads / 32) + warp] = bits;
            }
        }
    }
}

template <typename Config>
__global__ void gatherBitmapKernel(
    const uint32_t* results,
    KeyPlacement placement,
    uint32_t numRegions,
    const uint32_t* overflow,
    bool* output,
    size_t n
) {
    constexpr uint32_t items = gatherItemsPerThread;
    constexpr uint32_t tileSize = Config::blockSize * partitionItemsPerThread;
    if (*overflow != 0) {
        return;
    }
    extern __shared__ uint32_t runSlot[];
    const size_t tileRuns = static_cast<size_t>(blockIdx.x) * numRegions;
    for (uint32_t b = threadIdx.x; b < numRegions; b += blockDim.x) {
        runSlot[b] = placement.runSlot[tileRuns + b];
    }
    __syncthreads();

    const uint32_t rankBits = runRankBits(numRegions);
    auto bit = [&](uint32_t code) {
        const uint32_t slot = runSlot[code >> rankBits] + (code & ((1u << rankBits) - 1));
        return (results[slot / 32] >> (slot % 32)) & 1;
    };

    // Consecutive keys per thread: one vector load of placement codes and one vector store.
    static_assert(items == 8, "the vector path moves eight 16-bit indices and eight flags");
    const size_t first = static_cast<size_t>(blockIdx.x) * tileSize + threadIdx.x * items;
    if (first + items <= n && reinterpret_cast<uintptr_t>(output) % 8 == 0) {
        const uint4 s = *reinterpret_cast<const uint4*>(placement.keyRun + first);
        const uint32_t words[4] = {s.x, s.y, s.z, s.w};
        uint32_t packed[2] = {};
        _Pragma("unroll")
        for (uint32_t q = 0; q < items; ++q) {
            packed[q / 4] |= bit((words[q / 2] >> (16 * (q % 2))) & 0xffffu) << (8 * (q % 4));
        }
        *reinterpret_cast<uint2*>(output + first) = make_uint2(packed[0], packed[1]);
    } else {
        for (size_t idx = first; idx < min(first + items, n); ++idx) {
            output[idx] = bit(placement.keyRun[idx]);
        }
    }
}

template <typename Config, uint32_t NumShards, uint32_t Threads, uint32_t TileKeys>
__global__ void __launch_bounds__(Threads) directShardScatterKernel(
    const typename Config::KeyType* keys,
    size_t n,
    size_t numBuckets,
    uint32_t shardBits,
    uint32_t shardCap,
    uint32_t* shardCounts,
    typename Filter<Config>::RegionTagType* shardTags,
    uint32_t* overflow
) {
    using FilterType = Filter<Config>;
    using T = typename Config::KeyType;
    using RegionTagType = typename FilterType::RegionTagType;
    using BlockScan = cub::BlockScan<uint32_t, Threads, cub::BLOCK_SCAN_WARP_SCANS>;
    constexpr uint32_t itemsPerThread = TileKeys / Threads;
    constexpr uint32_t binsPerThread = NumShards / Threads;
    constexpr uint32_t noSlot = UINT32_MAX;

    __shared__ typename BlockScan::TempStorage scanStorage;
    extern __shared__ uint32_t smem[];
    uint32_t* const binArr = smem;
    uint32_t* const binGlobal = binArr + NumShards + 1u;
    auto* const staged = reinterpret_cast<RegionTagType*>(binGlobal + NumShards);

    const uint32_t tid = threadIdx.x;
    const size_t tileStart = static_cast<size_t>(blockIdx.x) * TileKeys;
    if (tileStart >= n) {
        return;
    }
    const uint32_t tileCount =
        static_cast<uint32_t>((n - tileStart) < TileKeys ? (n - tileStart) : TileKeys);
    const uint32_t localMask = (1u << shardBits) - 1u;

    for (uint32_t b = tid; b < NumShards; b += Threads) {
        binArr[b] = 0u;
    }
    if (tid == 0u) {
        binArr[NumShards] = 0u;
    }
    __syncthreads();

    RegionTagType myTag[itemsPerThread];
    uint32_t myShardRank[itemsPerThread];

    const bool fullVec = (sizeof(T) == 8) && (tileCount == TileKeys) &&
                         ((reinterpret_cast<uintptr_t>(keys + tileStart) & 15u) == 0u);
    if (fullVec) {
        const auto* const kVec = reinterpret_cast<const ulonglong2*>(keys + tileStart);
        _Pragma("unroll")
        for (uint32_t p = 0; p < itemsPerThread / 2u; ++p) {
            const ulonglong2 kv = kVec[p * Threads + tid];
            T ks[2];
            if constexpr (sizeof(T) == 8) {
                ks[0] = static_cast<T>(kv.x);
                ks[1] = static_cast<T>(kv.y);
            }
            _Pragma("unroll")
            for (uint32_t s = 0; s < 2u; ++s) {
                auto [bucket, fp] = FilterType::getPrimaryBucketAndFP(ks[s], numBuckets);
                const uint32_t shard = static_cast<uint32_t>(bucket >> shardBits);
                const uint32_t localB = static_cast<uint32_t>(bucket) & localMask;
                const uint32_t rank = atomicAdd(&binArr[shard], 1u);
                myTag[p * 2u + s] =
                    (static_cast<RegionTagType>(localB) << Config::bitsPerTag) | fp;
                myShardRank[p * 2u + s] = (shard << 16) | rank;
            }
        }
    } else {
        _Pragma("unroll")
        for (uint32_t k = 0; k < itemsPerThread; ++k) {
            const uint32_t j = k * Threads + tid;
            if (j < tileCount) {
                auto [bucket, fp] =
                    FilterType::getPrimaryBucketAndFP(keys[tileStart + j], numBuckets);
                const uint32_t shard = static_cast<uint32_t>(bucket >> shardBits);
                const uint32_t localB = static_cast<uint32_t>(bucket) & localMask;
                const uint32_t rank = atomicAdd(&binArr[shard], 1u);
                myTag[k] = (static_cast<RegionTagType>(localB) << Config::bitsPerTag) | fp;
                myShardRank[k] = (shard << 16) | rank;
            } else {
                myShardRank[k] = noSlot;
            }
        }
    }
    __syncthreads();

    uint32_t c[binsPerThread];
    _Pragma("unroll")
    for (uint32_t i = 0; i < binsPerThread; ++i) {
        const uint32_t b = tid * binsPerThread + i;
        const uint32_t cnt = binArr[b];
        c[i] = cnt;
        uint32_t gBase = noSlot;
        if (cnt > 0u) {
            const uint32_t off = atomicAdd(&shardCounts[b], cnt);
            if (off + cnt <= shardCap) {
                gBase = off;
            } else {
                atomicOr(overflow, 1u);
            }
        }
        binGlobal[b] = gBase;
    }
    uint32_t blockTotal = 0u;
    BlockScan(scanStorage).ExclusiveSum(c, c, blockTotal);
    _Pragma("unroll")
    for (uint32_t i = 0; i < binsPerThread; ++i) {
        binArr[tid * binsPerThread + i] = c[i];
    }
    if (tid == 0u) {
        binArr[NumShards] = blockTotal;
    }
    __syncthreads();

    _Pragma("unroll")
    for (uint32_t k = 0; k < itemsPerThread; ++k) {
        const uint32_t sr = myShardRank[k];
        if (sr != noSlot) {
            staged[binArr[sr >> 16] + (sr & 0xffffu)] = myTag[k];
        }
    }
    __syncthreads();

    constexpr uint32_t lanesPerBin = 4u;
    const uint32_t laneInGroup = tid & (lanesPerBin - 1u);
    const uint32_t groupId = tid / lanesPerBin;
    const uint32_t numGroups = Threads / lanesPerBin;
    for (uint32_t b = groupId; b < NumShards; b += numGroups) {
        const uint32_t gBase = binGlobal[b];
        if (gBase == noSlot) {
            continue;
        }
        const uint32_t sBase = binArr[b];
        const uint32_t cnt = binArr[b + 1u] - sBase;
        RegionTagType* const out = shardTags + static_cast<size_t>(b) * shardCap + gBase;
        for (uint32_t k = laneInGroup; k < cnt; k += lanesPerBin) {
            out[k] = staged[sBase + k];
        }
    }
}

template <typename Config, bool WithResults>
__global__ void __launch_bounds__(256, 6) subScatterStagedKernel(
    const typename Filter<Config>::RegionTagType* tags,
    const uint32_t* regionCounts,
    RegionLayout layout,
    uint32_t rStart,
    uint32_t tilesPerRegion,
    uint32_t numSub,
    uint32_t shardBits,
    uint32_t shardCap,
    uint32_t regionSubCap,
    typename Filter<Config>::RegionTagType* subTags,
    uint16_t* subKeyRun,
    uint32_t* subRunSlot,
    uint32_t* shardCounts,
    uint32_t* overflow
) {
    using RegionTagType = typename Filter<Config>::RegionTagType;
    constexpr uint32_t blockThreads = 256;
    constexpr uint32_t warpsPerBlock = blockThreads / 32u;
    constexpr uint32_t itemsPerThread = subScatterTileSize / blockThreads;  // 4 keys/thread
    constexpr uint32_t noSlot = UINT32_MAX;

    if (regionCounts[layout.numRegions] != 0) {
        return;
    }

    const uint32_t rRel = blockIdx.x / tilesPerRegion;
    const uint32_t tile = blockIdx.x % tilesPerRegion;
    const uint32_t r = rStart + rRel;
    const uint32_t count = min(regionCounts[r], layout.capacity);
    const uint32_t chunkStart = tile * subScatterTileSize;
    if (chunkStart >= count) {
        return;
    }
    const uint32_t chunkCount = min(subScatterTileSize, count - chunkStart);

    // Per-warp histograms padded to 33 avoid cross-warp SMEM atomic contention and bank conflicts,
    // keeping SMEM ~5.5 KiB so 2 blocks/SM backfill idle SM slots alongside shardSmemKernel.
    __shared__ uint32_t warpHist[warpsPerBlock][33];
    __shared__ uint32_t binStart[32];
    __shared__ uint32_t binCount[32];
    __shared__ uint32_t shardBase[32];
    __shared__ RegionTagType stagedTags[subScatterTileSize];

    const uint32_t warpId = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    if (lane < numSub) {
        warpHist[warpId][lane] = 0u;
    }
    __syncthreads();

    const size_t inBase = static_cast<size_t>(r) * layout.capacity + chunkStart;
    const size_t outSubBase = static_cast<size_t>(rRel) * regionSubCap;
    const size_t outKeyBase = static_cast<size_t>(rRel) * layout.capacity + chunkStart;
    const uint32_t subMask = numSub - 1;
    const uint32_t subShift = static_cast<uint32_t>(Config::bitsPerTag) + shardBits;

    RegionTagType myTag[itemsPerThread];
    uint32_t mySubRank[itemsPerThread];

    const bool fullVec = (chunkCount == subScatterTileSize) && (sizeof(RegionTagType) == 4) &&
                         (itemsPerThread == 4u) &&
                         ((reinterpret_cast<uintptr_t>(tags + inBase) & 15u) == 0u);
    if (fullVec) {
        const uint4 v = reinterpret_cast<const uint4*>(tags + inBase)[threadIdx.x];
        myTag[0] = static_cast<RegionTagType>(v.x);
        myTag[1] = static_cast<RegionTagType>(v.y);
        myTag[2] = static_cast<RegionTagType>(v.z);
        myTag[3] = static_cast<RegionTagType>(v.w);
        _Pragma("unroll")
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t sub = static_cast<uint32_t>(myTag[k] >> subShift) & subMask;
            const uint32_t rInWarp = atomicAdd(&warpHist[warpId][sub], 1u);
            mySubRank[k] = (sub << 16) | rInWarp;
        }
    } else {
        _Pragma("unroll")
        for (uint32_t k = 0; k < itemsPerThread; ++k) {
            const uint32_t localIdx = k * blockThreads + threadIdx.x;
            if (localIdx < chunkCount) {
                const RegionTagType entry = tags[inBase + localIdx];
                myTag[k] = entry;
                const uint32_t sub = static_cast<uint32_t>(entry >> subShift) & subMask;
                const uint32_t rInWarp = atomicAdd(&warpHist[warpId][sub], 1u);
                mySubRank[k] = (sub << 16) | rInWarp;
            }
        }
    }
    __syncthreads();

    // Warp 0 reduces warp histograms into per-warp offsets + total bin counts and claims slots.
    if (warpId == 0u) {
        uint32_t total = 0u;
        if (lane < numSub) {
            _Pragma("unroll")
            for (uint32_t w = 0; w < warpsPerBlock; ++w) {
                const uint32_t c = warpHist[w][lane];
                warpHist[w][lane] = total;
                total += c;
            }
        }
        uint32_t scan = total;
        _Pragma("unroll")
        for (uint32_t delta = 1; delta < 32u; delta <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, delta);
            if (lane >= delta) {
                scan += up;
            }
        }
        if (lane < numSub) {
            binStart[lane] = scan - total;
            binCount[lane] = total;
            uint32_t base = noSlot;
            if (total > 0u) {
                const uint32_t off = atomicAdd(&shardCounts[rRel * numSub + lane], total);
                if (off + total <= shardCap) {
                    base = lane * shardCap + off;
                } else {
                    atomicOr(overflow, 1u);
                }
            }
            shardBase[lane] = base;
            if constexpr (WithResults) {
                subRunSlot[(static_cast<size_t>(rRel) * tilesPerRegion + tile) * numSub + lane] =
                    base != noSlot ? base : 0u;
            }
        }
    }
    __syncthreads();

    if (fullVec) {
        uint16_t codes[4];
        _Pragma("unroll")
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t sub = mySubRank[k] >> 16;
            const uint32_t rank = warpHist[warpId][sub] + (mySubRank[k] & 0xffffu);
            stagedTags[binStart[sub] + rank] = myTag[k];
            if constexpr (WithResults) {
                codes[k] = static_cast<uint16_t>((sub << 10) | rank);
            }
        }
        if constexpr (WithResults) {
            const uint32_t lo =
                static_cast<uint32_t>(codes[0]) | (static_cast<uint32_t>(codes[1]) << 16);
            const uint32_t hi =
                static_cast<uint32_t>(codes[2]) | (static_cast<uint32_t>(codes[3]) << 16);
            reinterpret_cast<uint2*>(subKeyRun + outKeyBase)[threadIdx.x] = make_uint2(lo, hi);
        }
    } else {
        _Pragma("unroll")
        for (uint32_t k = 0; k < itemsPerThread; ++k) {
            const uint32_t localIdx = k * blockThreads + threadIdx.x;
            if (localIdx < chunkCount) {
                const uint32_t sub = mySubRank[k] >> 16;
                const uint32_t rank = warpHist[warpId][sub] + (mySubRank[k] & 0xffffu);
                stagedTags[binStart[sub] + rank] = myTag[k];
                if constexpr (WithResults) {
                    subKeyRun[outKeyBase + localIdx] = static_cast<uint16_t>((sub << 10) | rank);
                }
            }
        }
    }
    __syncthreads();

    // Flush each sub-shard's contiguous run with a dedicated warp (128-byte coalesced bursts).
    for (uint32_t sub = warpId; sub < numSub; sub += warpsPerBlock) {
        const uint32_t base = shardBase[sub];
        if (base != noSlot) {
            const uint32_t start = binStart[sub];
            const uint32_t cnt = binCount[sub];
            for (uint32_t rIdx = lane; rIdx < cnt; rIdx += 32u) {
                subTags[outSubBase + base + rIdx] = stagedTags[start + rIdx];
            }
        }
    }
}

template <typename Config, RegionOp Op>
__global__ void shardSmemKernel(
    const typename Filter<Config>::RegionTagType* subTags,
    const uint32_t* regionCounts,
    RegionLayout layout,
    uint32_t rStart,
    uint32_t numSub,
    uint32_t subBits,
    uint32_t shardBits,
    uint32_t shardCap,
    uint32_t regionSubCap,
    const uint32_t* shardCounts,
    uint32_t* subResults,
    bool filterEmpty,
    Filter<Config>* filter
) {
    if constexpr (!Filter<Config>::supportsSmemShardConfig()) {
        return;
    } else {
        namespace cg = cooperative_groups;
        using FilterType = Filter<Config>;
        using Bucket = typename FilterType::Bucket;
        using TagType = typename FilterType::TagType;
        using WordType = typename Bucket::WordType;
        using AltPolicy = typename Config::AltBucketPolicy;
        using BlockReduce = cub::BlockReduce<int32_t, shardThreads>;

        constexpr uint32_t shardBuckets = static_cast<uint32_t>(AltPolicy::localShardBuckets);
        constexpr uint32_t shardBucketMask = shardBuckets - 1u;
        constexpr uint32_t slotsPerBucket = static_cast<uint32_t>(Config::bucketSize);
        constexpr uint32_t slotMask = slotsPerBucket - 1u;
        constexpr uint32_t bitsPerTag = static_cast<uint32_t>(Config::bitsPerTag);
        constexpr uint32_t tagFpMask = static_cast<uint32_t>(FilterType::fpMask);
        constexpr uint32_t fullTagMask =
            bitsPerTag == 32 ? 0xffffffffu : ((1u << bitsPerTag) - 1u);
        constexpr uint32_t tagsPerWord32 = static_cast<uint32_t>(sizeof(uint32_t) / sizeof(TagType));
        constexpr uint32_t words32PerBucket =
            static_cast<uint32_t>(sizeof(Bucket) / sizeof(uint32_t));
        constexpr uint32_t words32PerWord =
            static_cast<uint32_t>(sizeof(WordType) / sizeof(uint32_t));
        constexpr uint32_t shardSlots = shardBuckets * slotsPerBucket;
        constexpr uint32_t overflowWordCount = (shardSlots + 31u) / 32u;

        if (regionCounts[layout.numRegions] != 0) {
            return;
        }

        const uint32_t rRel = blockIdx.x / numSub;
        const uint32_t s = blockIdx.x % numSub;
        const uint32_t r = rStart + rRel;
        const uint32_t shardCount = min(shardCounts[rRel * numSub + s], shardCap);
        if (shardCount == 0) {
            return;
        }

        const uint32_t shardOff = s * shardCap;
        const size_t tagBase = static_cast<size_t>(rRel) * regionSubCap + shardOff;
        const size_t globalBucketBase =
            ((static_cast<size_t>(r) << subBits) | static_cast<size_t>(s)) << shardBits;
        auto* const globalBuckets = filter->d_buckets + globalBucketBase;

        extern __shared__ uint4 smemRaw[];

        if constexpr (Op == RegionOp::Contains || Op == RegionOp::Delete) {
            // Cooperative Groups partition: one lane per 16-byte uint4 for wide buckets (>=64 B),
            // or cgTileSize = 1 for compact buckets (<=32 B) so all 1024 threads run independent keys.
            constexpr uint32_t rawTile =
                sizeof(Bucket) <= 32 ? 1u : static_cast<uint32_t>(sizeof(Bucket) / sizeof(uint4));
            constexpr uint32_t cgTileSize = rawTile <= 32u ? rawTile : 32u;
            static_assert(cgTileSize <= 32u && (cgTileSize & (cgTileSize - 1u)) == 0u);
            constexpr uint32_t tilesPerBlock = shardThreads / cgTileSize;
            constexpr uint32_t tilesPerWarp = 32u / cgTileSize;
            constexpr uint32_t wordsPerVec4 =
                static_cast<uint32_t>(sizeof(uint4) / sizeof(WordType));
            constexpr uint32_t vecsPerBucket =
                static_cast<uint32_t>(sizeof(Bucket) / sizeof(uint4));

            auto tile = cg::tiled_partition<cgTileSize>(cg::this_thread_block());
            const uint32_t tileId = threadIdx.x / cgTileSize;
            const uint32_t tileRank = tile.thread_rank();
            const uint32_t warpId = threadIdx.x >> 5;
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t tileLaneBase = lane & ~(cgTileSize - 1u);
            constexpr uint32_t tileFullMask =
                cgTileSize == 32u ? 0xffffffffu : ((1u << cgTileSize) - 1u);

            // Uniform-mask collectives preserve Cooperative Groups tile partitioning while
            // avoiding non-uniform membermask BRA.DIV serialization on SM70+.
            auto tileBallot = [&](bool pred) -> uint32_t {
                if constexpr (cgTileSize == 1u) {
                    return pred ? 1u : 0u;
                } else if constexpr (cgTileSize == 32u) {
                    return tile.ballot(pred);
                } else {
                    return (__ballot_sync(0xffffffffu, pred) >> tileLaneBase) & tileFullMask;
                }
            };
            auto tileAny = [&](bool pred) -> bool {
                if constexpr (cgTileSize == 1u) {
                    return pred;
                } else if constexpr (cgTileSize == 32u) {
                    return tile.any(pred);
                } else {
                    return tileBallot(pred) != 0u;
                }
            };
            auto tileShfl = [&](int val, uint32_t srcRank) -> int {
                if constexpr (cgTileSize == 1u) {
                    return val;
                } else if constexpr (cgTileSize == 32u) {
                    return tile.shfl(val, srcRank);
                } else {
                    return __shfl_sync(0xffffffffu, val, static_cast<int>(srcRank), cgTileSize);
                }
            };

            __shared__ typename BlockReduce::TempStorage reduceStorage;
            __shared__ uint32_t resBuf[32];

            auto* const gVec = reinterpret_cast<uint4*>(globalBuckets);
            for (uint32_t i = threadIdx.x; i < 4096u; i += shardThreads) {
                smemRaw[i] = gVec[i];
            }
            __syncthreads();

            auto* const smemBucketWords = reinterpret_cast<WordType*>(smemRaw);
            auto* const smemWords32 = reinterpret_cast<uint32_t*>(smemRaw);

            // Vectorized SMEM scan of bucket `b` across the cooperative tile.
            auto scanBucketSmemCG =
                [&](bool active, uint32_t b, TagType fp, bool checkOverflow, bool& ovOut)
                -> uint32_t {
                uint32_t localMatchMask = 0u;
                ovOut = false;
                if (!active) {
                    return 0u;
                }
                const WordType rep = detail::replicateTag<TagType, WordType>(fp);
                const uint32_t ovWord = static_cast<uint32_t>(Bucket::overflowWord(fp));
                const WordType ovBit = Bucket::overflowBit(fp);
                if constexpr (sizeof(Bucket) >= sizeof(uint4)) {
                    constexpr uint32_t vecsPerLane = vecsPerBucket / cgTileSize;
                    _Pragma("unroll")
                    for (uint32_t vi = 0; vi < vecsPerLane; ++vi) {
                        const uint32_t vecIdx = tileRank + vi * cgTileSize;
                        const uint4 v = smemRaw[b * vecsPerBucket + vecIdx];
                        WordType laneWords[wordsPerVec4];
                        if constexpr (sizeof(WordType) == 8) {
                            laneWords[0] = (static_cast<uint64_t>(v.y) << 32) | v.x;
                            laneWords[1] = (static_cast<uint64_t>(v.w) << 32) | v.z;
                        } else {
                            laneWords[0] = v.x;
                            laneWords[1] = v.y;
                            laneWords[2] = v.z;
                            laneWords[3] = v.w;
                        }
                        _Pragma("unroll")
                        for (uint32_t k = 0; k < wordsPerVec4; ++k) {
                            const uint32_t wIdx = vecIdx * wordsPerVec4 + k;
                            if (Bucket::fpZeroMask(laneWords[k] ^ rep) != 0) {
                                localMatchMask |= 1u << (vi * wordsPerVec4 + k);
                            }
                            if (checkOverflow && wIdx == ovWord) {
                                ovOut |= (laneWords[k] & ovBit) != 0;
                            }
                        }
                    }
                } else {
                    _Pragma("unroll")
                    for (uint32_t wIdx = 0; wIdx < Bucket::wordCount; ++wIdx) {
                        const WordType wordVal = smemBucketWords[b * Bucket::wordCount + wIdx];
                        if (Bucket::fpZeroMask(wordVal ^ rep) != 0) {
                            localMatchMask |= 1u << wIdx;
                        }
                        if (checkOverflow && wIdx == ovWord) {
                            ovOut |= (wordVal & ovBit) != 0;
                        }
                    }
                }
                return localMatchMask;
            };

            auto casRemoveWord = [&](uint32_t* bw, uint32_t wIdx, TagType fp) -> bool {
                _Pragma("unroll")
                for (uint32_t h = 0; h < words32PerWord; ++h) {
                    uint32_t* const wordPtr = &bw[wIdx * words32PerWord + h];
                    uint32_t expected = *wordPtr;
#ifndef CUCKOO_FILTER_COUNT_DELETE_CAS
                    _Pragma("unroll")
                    for (uint32_t slot32 = 0; slot32 < tagsPerWord32; ++slot32) {
                        const uint32_t sh = slot32 * bitsPerTag;
                        if (((expected >> sh) & tagFpMask) == static_cast<uint32_t>(fp)) {
                            const uint32_t old = atomicAnd(wordPtr, ~(tagFpMask << sh));
                            if (((old >> sh) & tagFpMask) == static_cast<uint32_t>(fp)) {
                                return true;
                            }
                        }
                    }
#else
                    while (true) {
                        uint32_t desired = expected;
                        bool foundSlot = false;
                        _Pragma("unroll")
                        for (uint32_t slot32 = 0; slot32 < tagsPerWord32; ++slot32) {
                            const uint32_t sh = slot32 * bitsPerTag;
                            if (((expected >> sh) & tagFpMask) == static_cast<uint32_t>(fp)) {
                                desired = expected & ~(tagFpMask << sh);
                                foundSlot = true;
                                break;
                            }
                        }
                        if (!foundSlot) {
                            break;
                        }
                        filter->d_deleteCasAttempts->fetch_add(1, cuda::memory_order_relaxed);
                        const uint32_t old = atomicCAS(wordPtr, expected, desired);
                        if (old == expected) {
                            return true;
                        }
                        filter->d_deleteCasFailures->fetch_add(1, cuda::memory_order_relaxed);
                        expected = old;
                    }
#endif
                }
                return false;
            };

            auto probeSmemCG = [&](bool active, uint32_t b, TagType fp, bool* overflowOut) -> bool {
                if constexpr (cgTileSize == 1u) {
                    if (!active) {
                        return false;
                    }
                }
                bool ov = false;
                const uint32_t localMatchMask =
                    scanBucketSmemCG(active, b, fp, overflowOut != nullptr, ov);
                const bool anyHit = tileAny(localMatchMask != 0u);
                if (overflowOut != nullptr) {
                    *overflowOut = tileAny(!anyHit && ov);
                }
                return anyHit;
            };

            auto tryRemoveSmemCG =
                [&](bool active, uint32_t b, TagType fp, bool* overflowOut) -> bool {
                if constexpr (cgTileSize == 1u) {
                    if (!active) {
                        return false;
                    }
#ifndef CUCKOO_FILTER_COUNT_DELETE_CAS
                    // Fast zero-spill single-site lock-free atomicAnd removal for compact buckets.
                    // Keeping all indices compile-time constant prevents local-memory spills.
                    const WordType rep = detail::replicateTag<TagType, WordType>(fp);
                    WordType firstMask = 0;
                    uint32_t firstW = 0u;
                    uint32_t matchWordBits = 0u;
                    bool ovFound = false;
                    const uint32_t ovW = static_cast<uint32_t>(Bucket::overflowWord(fp));
                    const WordType ovBit = Bucket::overflowBit(fp);

                    auto inspectWord = [&](uint32_t w, WordType val) {
                        const WordType m = Bucket::fpZeroMask(val ^ rep);
                        if (m != 0) {
                            matchWordBits |= 1u << w;
                            if (firstMask == 0) {
                                firstMask = m;
                                firstW = w;
                            }
                        }
                        if (overflowOut != nullptr && w == ovW && (val & ovBit) != 0) {
                            ovFound = true;
                        }
                    };

                    if constexpr (sizeof(Bucket) >= sizeof(uint4)) {
                        _Pragma("unroll")
                        for (uint32_t vi = 0; vi < vecsPerBucket; ++vi) {
                            const uint4 v = smemRaw[b * vecsPerBucket + vi];
                            if constexpr (sizeof(WordType) == 8) {
                                inspectWord(vi * 2u, (static_cast<uint64_t>(v.y) << 32) | v.x);
                                inspectWord(vi * 2u + 1u, (static_cast<uint64_t>(v.w) << 32) | v.z);
                            } else {
                                inspectWord(vi * 4u + 0u, v.x);
                                inspectWord(vi * 4u + 1u, v.y);
                                inspectWord(vi * 4u + 2u, v.z);
                                inspectWord(vi * 4u + 3u, v.w);
                            }
                        }
                    } else {
                        _Pragma("unroll")
                        for (uint32_t w = 0; w < Bucket::wordCount; ++w) {
                            inspectWord(w, smemBucketWords[b * Bucket::wordCount + w]);
                        }
                    }

                    if (firstMask != 0) {
                        auto firstBit = [](WordType m) -> uint32_t {
                            if constexpr (sizeof(WordType) == 4) {
                                return static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                            } else {
                                return static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                            }
                        };
                        uint32_t* const bw = smemWords32 + b * words32PerBucket;
                        auto clearSlot = [&](uint32_t wIdx, uint32_t bitPos) -> bool {
                            const uint32_t slotInW = bitPos / bitsPerTag;
                            const uint32_t w32 = wIdx * words32PerWord + (slotInW / tagsPerWord32);
                            const uint32_t sh = (slotInW % tagsPerWord32) * bitsPerTag;
                            const uint32_t old = atomicAnd(&bw[w32], ~(tagFpMask << sh));
                            return ((old >> sh) & tagFpMask) == static_cast<uint32_t>(fp);
                        };

                        const uint32_t bit0 = firstBit(firstMask);
                        if (clearSlot(firstW, bit0)) {
                            return true;
                        }
                        // Rare duplicate-fp race on the exact same slot: re-check matching words.
                        uint32_t remWords = matchWordBits;
                        while (remWords != 0u) {
                            const uint32_t w = static_cast<uint32_t>(__ffs(remWords) - 1);
                            remWords &= remWords - 1u;
                            if (casRemoveWord(bw, w, fp)) {
                                return true;
                            }
                        }
                    }
                    if (overflowOut != nullptr) {
                        *overflowOut = ovFound;
                    }
                    return false;
#endif
                }
                bool ov = false;
                const uint32_t localMatchMask =
                    scanBucketSmemCG(active, b, fp, overflowOut != nullptr, ov);

                if constexpr (cgTileSize == 1u) {
                    if (localMatchMask != 0u) {
                        constexpr uint32_t wc = static_cast<uint32_t>(Bucket::wordCount);
                        constexpr uint32_t wcMask = wc - 1u;
                        const uint32_t startW =
                            (static_cast<uint32_t>(fp) & slotMask) / Bucket::tagsPerWord;
                        uint32_t rotMask = ((localMatchMask | (localMatchMask << wc)) >> startW) &
                                           ((1u << wc) - 1u);
                        uint32_t* const bw = smemWords32 + b * words32PerBucket;
                        while (rotMask != 0u) {
                            const uint32_t step = static_cast<uint32_t>(__ffs(rotMask) - 1);
                            const uint32_t wIdx = (startW + step) & wcMask;
                            rotMask &= rotMask - 1u;
                            if (casRemoveWord(bw, wIdx, fp)) {
                                return true;
                            }
                        }
                    }
                    if (overflowOut != nullptr) {
                        *overflowOut = ov;
                    }
                    return false;
                } else {
                    const uint32_t laneMask = tileBallot(localMatchMask != 0u);
                    const uint32_t startLane =
                        ((static_cast<uint32_t>(fp) & slotMask) /
                         (Bucket::tagsPerWord * wordsPerVec4)) &
                        (cgTileSize - 1u);
                    uint32_t rotMask = 0u;
                    if (laneMask != 0u) {
                        rotMask = (startLane == 0u)
                                      ? laneMask
                                      : (((laneMask >> startLane) |
                                          (laneMask << (cgTileSize - startLane))) &
                                         tileFullMask);
                    }
                    bool removedAny = false;
                    while (__any_sync(0xffffffffu, rotMask != 0u)) {
                        const bool hasWork = rotMask != 0u;
                        uint32_t winner = 0u;
                        int removed = 0;
                        if (hasWork) {
                            const uint32_t step = static_cast<uint32_t>(__ffs(rotMask) - 1);
                            winner = (startLane + step) & (cgTileSize - 1u);
                            rotMask &= rotMask - 1u;
                            if (tileRank == winner) {
                                uint32_t* const bw = smemWords32 + b * words32PerBucket;
                                uint32_t wm = localMatchMask;
                                while (wm != 0u && !removed) {
                                    const uint32_t localBit = static_cast<uint32_t>(__ffs(wm) - 1);
                                    wm &= wm - 1u;
                                    const uint32_t vi = localBit / wordsPerVec4;
                                    const uint32_t k = localBit % wordsPerVec4;
                                    const uint32_t wIdx =
                                        (tileRank + vi * cgTileSize) * wordsPerVec4 + k;
                                    if (casRemoveWord(bw, wIdx, fp)) {
                                        removed = 1;
                                    }
                                }
                            }
                        }
                        const int tileRemoved = tileShfl(removed, winner);
                        if (hasWork && tileRemoved != 0) {
                            removedAny = true;
                            rotMask = 0u;
                        }
                    }
                    if (overflowOut != nullptr) {
                        *overflowOut = tileAny(!removedAny && ov);
                    }
                    return removedAny;
                }
            };

            int32_t changed = 0;
            using RegionTagType = typename FilterType::RegionTagType;
            const bool vecFast =
                (cgTileSize == 1u) && (sizeof(RegionTagType) == 4) &&
                ((reinterpret_cast<uintptr_t>(subTags + tagBase) & 15u) == 0u);
            uint32_t scalarStart = 0u;
            if (vecFast) {
                const uint32_t vecCount = (shardCount / 32u) * 8u;
                scalarStart = vecCount * 4u;
                const auto* const vTags = reinterpret_cast<const uint4*>(subTags + tagBase);
                for (uint32_t vBase = 0; vBase < vecCount; vBase += shardThreads) {
                    const uint32_t v = vBase + threadIdx.x;
                    uint32_t ok4 = 0u;
                    if (v < vecCount) {
                        const uint4 q = vTags[v];
                        const RegionTagType es[4] = {
                            static_cast<RegionTagType>(q.x),
                            static_cast<RegionTagType>(q.y),
                            static_cast<RegionTagType>(q.z),
                            static_cast<RegionTagType>(q.w),
                        };
                        _Pragma("unroll")
                        for (uint32_t k = 0; k < 4u; ++k) {
                            const uint32_t b1 =
                                static_cast<uint32_t>(es[k] >> Config::bitsPerTag) &
                                shardBucketMask;
                            const auto fp = static_cast<TagType>(es[k] & FilterType::fpMask);
                            bool ov = false;
                            bool ok;
                            if constexpr (Op == RegionOp::Contains) {
                                ok = probeSmemCG(true, b1, fp, &ov);
                                if (!ok && ov) {
                                    ok = probeSmemCG(
                                        true, AltPolicy::getAlternateLocalBucket(b1, fp), fp,
                                        nullptr
                                    );
                                }
                            } else {
                                ok = tryRemoveSmemCG(true, b1, fp, &ov);
                                if (!ok && ov) {
                                    ok = tryRemoveSmemCG(
                                        true, AltPolicy::getAlternateLocalBucket(b1, fp), fp,
                                        nullptr
                                    );
                                }
                                changed += ok ? 1 : 0;
                            }
                            if (ok) {
                                ok4 |= 1u << k;
                            }
                        }
                    }
                    if (subResults != nullptr) {
                        uint32_t w32 = ok4 << ((lane & 7u) * 4u);
                        w32 |= __shfl_xor_sync(0xffffffffu, w32, 1u);
                        w32 |= __shfl_xor_sync(0xffffffffu, w32, 2u);
                        w32 |= __shfl_xor_sync(0xffffffffu, w32, 4u);
                        if ((lane & 7u) == 0u && v < vecCount) {
                            subResults[(tagBase + v * 4u) >> 5] = w32;
                        }
                    }
                }
            }

            for (uint32_t base = scalarStart; base < shardCount; base += tilesPerBlock) {
                const uint32_t j = base + tileId;
                const bool active = j < shardCount;
                uint32_t b1 = 0u;
                TagType fp = 0;
                if (active) {
                    const auto entry = subTags[tagBase + j];
                    b1 = static_cast<uint32_t>(entry >> Config::bitsPerTag) & shardBucketMask;
                    fp = static_cast<TagType>(entry & FilterType::fpMask);
                }
                bool ok = false;
                bool overflow = false;
                if constexpr (Op == RegionOp::Contains) {
                    ok = probeSmemCG(active, b1, fp, &overflow);
                    const bool needAlt = active && !ok && overflow;
                    if (cgTileSize == 1u ? needAlt : __any_sync(0xffffffffu, needAlt)) {
                        const uint32_t b2 =
                            needAlt ? AltPolicy::getAlternateLocalBucket(b1, fp) : 0u;
                        ok |= probeSmemCG(needAlt, b2, fp, nullptr);
                    }
                } else {
                    ok = tryRemoveSmemCG(active, b1, fp, &overflow);
                    const bool needAlt = active && !ok && overflow;
                    if (cgTileSize == 1u ? needAlt : __any_sync(0xffffffffu, needAlt)) {
                        const uint32_t b2 =
                            needAlt ? AltPolicy::getAlternateLocalBucket(b1, fp) : 0u;
                        ok |= tryRemoveSmemCG(needAlt, b2, fp, nullptr);
                    }
                    if (tileRank == 0) {
                        changed += ok ? 1 : 0;
                    }
                }

                if (subResults != nullptr) {
                    if constexpr (cgTileSize == 1u) {
                        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
                        if (lane == 0 && (base + warpId * 32u) < shardCount) {
                            subResults[(tagBase + base) / 32u + warpId] = bits;
                        }
                    } else if constexpr (cgTileSize == 2u) {
                        const uint32_t raw = __ballot_sync(0xffffffffu, ok);
                        if (lane == 0 && (base + warpId * 16u) < shardCount) {
                            uint16_t packed = 0;
                            _Pragma("unroll")
                            for (uint32_t k = 0; k < 16u; ++k) {
                                packed |= static_cast<uint16_t>(((raw >> (k * 2u)) & 1u) << k);
                            }
                            reinterpret_cast<uint16_t*>(subResults)[(tagBase + base) / 16u + warpId] =
                                packed;
                        }
                    } else if constexpr (cgTileSize == 4u) {
                        const uint32_t raw = __ballot_sync(0xffffffffu, ok);
                        if (lane == 0 && (base + warpId * 8u) < shardCount) {
                            uint8_t packed = 0;
                            _Pragma("unroll")
                            for (uint32_t k = 0; k < 8u; ++k) {
                                packed |= static_cast<uint8_t>(((raw >> (k * 4u)) & 1u) << k);
                            }
                            reinterpret_cast<uint8_t*>(subResults)[(tagBase + base) / 8u + warpId] =
                                packed;
                        }
                    } else {
                        constexpr uint32_t resWords = SDIV(tilesPerBlock, 32u);
                        if (threadIdx.x < resWords) {
                            resBuf[threadIdx.x] = 0u;
                        }
                        __syncthreads();
                        if (tileRank == 0 && ok) {
                            atomicOr(&resBuf[tileId >> 5], 1u << (tileId & 31u));
                        }
                        __syncthreads();
                        if (threadIdx.x < resWords && (base + threadIdx.x * 32u) < shardCount) {
                            subResults[(tagBase + base) / 32u + threadIdx.x] = resBuf[threadIdx.x];
                        }
                        __syncthreads();
                    }
                }
            }

            if constexpr (Op == RegionOp::Delete) {
                __syncthreads();
                for (uint32_t i = threadIdx.x; i < 4096u; i += shardThreads) {
                    gVec[i] = smemRaw[i];
                }
                const int32_t blockSum = BlockReduce(reduceStorage).Sum(changed);
                if (threadIdx.x == 0 && blockSum > 0) {
                    filter->d_numOccupied->fetch_sub(blockSum, cuda::memory_order_relaxed);
                }
            }
            (void)tilesPerWarp;
        } else {
            // Op == RegionOp::Insert: generic over any power-of-2 bucketSize (4..128) and
            // bitsPerTag (8/16/32). Uses unpacked 32-bit per-bucket counts when <=2048 buckets
            // (zero cross-bucket atomic collision) and packed 16-bit pairs for larger counts.
            constexpr bool unpackedCounts = shardBuckets <= 2048u;
            constexpr uint32_t countWords =
                unpackedCounts ? shardBuckets : ((shardBuckets + 1u) / 2u);
            constexpr uint32_t balanceThresh =
                slotsPerBucket >= 8u ? (slotsPerBucket * 7u) / 8u : slotsPerBucket;

            __shared__ typename BlockReduce::TempStorage reduceStorage;
            __shared__ uint32_t evictCount;

            auto* const smemTags = reinterpret_cast<TagType*>(smemRaw);
            auto* const smemWords32 = reinterpret_cast<uint32_t*>(smemRaw);
            auto* const slotCounts = reinterpret_cast<uint32_t*>(smemTags + shardSlots);
            auto* const overflowWords = slotCounts + countWords;
            auto* const placedBits = overflowWords + overflowWordCount;
            auto* const evictQueue =
                reinterpret_cast<uint16_t*>(placedBits + shardMaxWaveKeys / 32u);

            auto getSlotCount = [&](uint32_t b) -> uint32_t {
                if constexpr (unpackedCounts) {
                    return slotCounts[b];
                } else {
                    return (slotCounts[b >> 1] >> ((b & 1u) * 16u)) & 0xffffu;
                }
            };
            auto incSlotCount = [&](uint32_t b) -> uint32_t {
                if constexpr (unpackedCounts) {
                    return atomicAdd(&slotCounts[b], 1u);
                } else {
                    const uint32_t sh = (b & 1u) * 16u;
                    return (atomicAdd(&slotCounts[b >> 1], 1u << sh) >> sh) & 0xffffu;
                }
            };
            auto clampAllSlotCounts = [&]() {
                if constexpr (unpackedCounts) {
                    for (uint32_t b = threadIdx.x; b < shardBuckets; b += shardThreads) {
                        if (slotCounts[b] > slotsPerBucket) {
                            slotCounts[b] = slotsPerBucket;
                        }
                    }
                } else {
                    for (uint32_t p = threadIdx.x; p < countWords; p += shardThreads) {
                        const uint32_t v = slotCounts[p];
                        const uint32_t lo = min(v & 0xffffu, slotsPerBucket);
                        const uint32_t hi = min(v >> 16, slotsPerBucket);
                        slotCounts[p] = lo | (hi << 16);
                    }
                }
            };

            if (filterEmpty) {
                for (uint32_t i = threadIdx.x; i < 4096u; i += shardThreads) {
                    smemRaw[i] = make_uint4(0u, 0u, 0u, 0u);
                }
                for (uint32_t i = threadIdx.x; i < countWords; i += shardThreads) {
                    slotCounts[i] = 0u;
                }
                for (uint32_t i = threadIdx.x; i < overflowWordCount; i += shardThreads) {
                    overflowWords[i] = 0u;
                }
            } else {
                const auto* const gVec = reinterpret_cast<const uint4*>(globalBuckets);
                for (uint32_t i = threadIdx.x; i < 4096u; i += shardThreads) {
                    smemRaw[i] = gVec[i];
                }
                for (uint32_t i = threadIdx.x; i < overflowWordCount; i += shardThreads) {
                    overflowWords[i] = 0u;
                }
                __syncthreads();
                if constexpr (unpackedCounts) {
                    for (uint32_t b = threadIdx.x; b < shardBuckets; b += shardThreads) {
                        TagType* const bt = smemTags + b * slotsPerBucket;
                        uint32_t cnt = 0u;
                        for (uint32_t slot = 0; slot < slotsPerBucket; ++slot) {
                            const uint32_t raw = static_cast<uint32_t>(bt[slot]);
                            if ((raw >> (bitsPerTag - 1u)) & 1u) {
                                const uint32_t bitIdx = b * slotsPerBucket + slot;
                                atomicOr(&overflowWords[bitIdx >> 5], 1u << (bitIdx & 31u));
                            }
                            const auto fp = static_cast<TagType>(raw & tagFpMask);
                            if (fp != 0) {
                                bt[cnt++] = fp;
                            }
                        }
                        for (uint32_t slot = cnt; slot < slotsPerBucket; ++slot) {
                            bt[slot] = 0;
                        }
                        slotCounts[b] = cnt;
                    }
                } else {
                    for (uint32_t p = threadIdx.x; p < countWords; p += shardThreads) {
                        uint32_t countsPair = 0u;
                        _Pragma("unroll")
                        for (uint32_t half = 0; half < 2u; ++half) {
                            const uint32_t b = p * 2u + half;
                            if (b >= shardBuckets) {
                                break;
                            }
                            TagType* const bt = smemTags + b * slotsPerBucket;
                            uint32_t cnt = 0u;
                            for (uint32_t slot = 0; slot < slotsPerBucket; ++slot) {
                                const uint32_t raw = static_cast<uint32_t>(bt[slot]);
                                if ((raw >> (bitsPerTag - 1u)) & 1u) {
                                    const uint32_t bitIdx = b * slotsPerBucket + slot;
                                    atomicOr(&overflowWords[bitIdx >> 5], 1u << (bitIdx & 31u));
                                }
                                const auto fp = static_cast<TagType>(raw & tagFpMask);
                                if (fp != 0) {
                                    bt[cnt++] = fp;
                                }
                            }
                            for (uint32_t slot = cnt; slot < slotsPerBucket; ++slot) {
                                bt[slot] = 0;
                            }
                            countsPair |= cnt << (half * 16u);
                        }
                        slotCounts[p] = countsPair;
                    }
                }
            }
            __syncthreads();

            auto markOverflowSmem = [&](uint32_t b, TagType fp) {
                const uint32_t bitIdx = b * slotsPerBucket + (static_cast<uint32_t>(fp) & slotMask);
                atomicOr(&overflowWords[bitIdx >> 5], 1u << (bitIdx & 31u));
            };

            auto tryInsertSmem = [&](uint32_t b, TagType fp) -> bool {
                uint32_t* const bw = smemWords32 + b * words32PerBucket;
                const uint32_t startW =
                    min(getSlotCount(b), slotsPerBucket - 1u) / tagsPerWord32;
                for (uint32_t step = 0; step < words32PerBucket; ++step) {
                    const uint32_t wIdx = (startW + step) & (words32PerBucket - 1u);
                    uint32_t expected = bw[wIdx];
                    while (true) {
                        uint32_t desired = expected;
                        bool foundEmpty = false;
                        _Pragma("unroll")
                        for (uint32_t slot32 = 0; slot32 < tagsPerWord32; ++slot32) {
                            const uint32_t sh = slot32 * bitsPerTag;
                            if (((expected >> sh) & fullTagMask) == 0u) {
                                desired = expected | (static_cast<uint32_t>(fp) << sh);
                                foundEmpty = true;
                                break;
                            }
                        }
                        if (!foundEmpty) {
                            break;
                        }
                        const uint32_t old = atomicCAS(&bw[wIdx], expected, desired);
                        if (old == expected) {
                            return true;
                        }
                        expected = old;
                    }
                }
                return false;
            };

            auto runEvictBatch = [&](uint32_t waveBase, uint32_t batchCount) {
                constexpr uint32_t lookaheadLimit = slotsPerBucket < 8u ? slotsPerBucket : 8u;
                for (uint32_t q = threadIdx.x; q < batchCount; q += shardThreads) {
                    const uint32_t j = evictQueue[q];
                    const auto entry = subTags[tagBase + waveBase + j];
                    const uint32_t b1 =
                        static_cast<uint32_t>(entry >> Config::bitsPerTag) & shardBucketMask;
                    const auto fp = static_cast<TagType>(entry & FilterType::fpMask);
                    const uint32_t b2 = AltPolicy::getAlternateLocalBucket(b1, fp);

                    uint32_t curBucket = (fp & 1u) == 0u ? b1 : b2;
                    TagType curFp = fp;
                    bool placed = false;

                    for (uint32_t ev = 0; ev < Config::maxEvictions; ++ev) {
                        uint32_t victimSlot =
                            (static_cast<uint32_t>(curFp) + (ev + 1u) * 0x9E3779B1u) & slotMask;
                        _Pragma("unroll")
                        for (uint32_t k = 0; k < lookaheadLimit; ++k) {
                            const uint32_t slot =
                                (static_cast<uint32_t>(curFp) + k * 5u + ev) & slotMask;
                            const TagType candFp = smemTags[curBucket * slotsPerBucket + slot];
                            if (candFp == 0) {
                                victimSlot = slot;
                                break;
                            }
                            const uint32_t altB =
                                AltPolicy::getAlternateLocalBucket(curBucket, candFp);
                            if (getSlotCount(altB) < slotsPerBucket) {
                                victimSlot = slot;
                                break;
                            }
                        }

                        uint32_t* const wordPtr = smemWords32 + curBucket * words32PerBucket +
                                                  (victimSlot / tagsPerWord32);
                        const uint32_t shift = (victimSlot % tagsPerWord32) * bitsPerTag;
                        const uint32_t keepMask = ~(fullTagMask << shift);
                        uint32_t expected = *wordPtr;
                        TagType evictedFp;
                        while (true) {
                            evictedFp = static_cast<TagType>((expected >> shift) & fullTagMask);
                            const uint32_t desired =
                                (expected & keepMask) | (static_cast<uint32_t>(curFp) << shift);
                            const uint32_t old = atomicCAS(wordPtr, expected, desired);
                            if (old == expected) {
                                break;
                            }
                            expected = old;
                        }
                        if (evictedFp == 0) {
                            incSlotCount(curBucket);
                            placed = true;
                            break;
                        }
#ifdef CUCKOO_FILTER_COUNT_EVICTIONS
                        filter->d_numEvictions->fetch_add(1, cuda::memory_order_relaxed);
#endif
                        markOverflowSmem(curBucket, evictedFp);
                        const uint32_t altB =
                            AltPolicy::getAlternateLocalBucket(curBucket, evictedFp);
                        if (tryInsertSmem(altB, evictedFp)) {
                            incSlotCount(altB);
                            placed = true;
                            break;
                        }
                        curBucket = altB;
                        curFp = evictedFp;
                    }

                    if (placed) {
                        atomicOr(&placedBits[j >> 5], 1u << (j & 31u));
                    }
                }
            };

            using RegionTagType = typename FilterType::RegionTagType;
            auto placeKeyP2C = [&](uint32_t j, RegionTagType entry) -> bool {
                const uint32_t b1 =
                    static_cast<uint32_t>(entry >> Config::bitsPerTag) & shardBucketMask;
                const auto fp = static_cast<TagType>(entry & FilterType::fpMask);
                uint32_t c1 = getSlotCount(b1);
                if (c1 < balanceThresh) {
                    const uint32_t pos = incSlotCount(b1);
                    if (pos < slotsPerBucket) {
                        smemTags[b1 * slotsPerBucket + pos] = fp;
                        return true;
                    }
                    c1 = slotsPerBucket;
                }
                const uint32_t b2 = AltPolicy::getAlternateLocalBucket(b1, fp);
                const uint32_t c2 = getSlotCount(b2);
                if (c2 < c1 && c2 < slotsPerBucket) {
                    const uint32_t pos = incSlotCount(b2);
                    if (pos < slotsPerBucket) {
                        smemTags[b2 * slotsPerBucket + pos] = fp;
                        markOverflowSmem(b1, fp);
                        return true;
                    }
                }
                if (c1 < slotsPerBucket) {
                    const uint32_t pos = incSlotCount(b1);
                    if (pos < slotsPerBucket) {
                        smemTags[b1 * slotsPerBucket + pos] = fp;
                        return true;
                    }
                }
                if (getSlotCount(b2) < slotsPerBucket) {
                    const uint32_t pos = incSlotCount(b2);
                    if (pos < slotsPerBucket) {
                        smemTags[b2 * slotsPerBucket + pos] = fp;
                        markOverflowSmem(b1, fp);
                        return true;
                    }
                }
                markOverflowSmem(b1, fp);
                const uint32_t qPos = atomicAdd(&evictCount, 1u);
                if (qPos < shardMaxEvictQueue) {
                    evictQueue[qPos] = static_cast<uint16_t>(j);
                }
                return false;
            };

            const uint32_t lane = threadIdx.x & 31u;
            int32_t totalInserted = 0;

            for (uint32_t waveBase = 0; waveBase < shardCount; waveBase += shardMaxWaveKeys) {
                const uint32_t waveCount = min(shardMaxWaveKeys, shardCount - waveBase);
                const uint32_t waveWords = SDIV(waveCount, 32u);
                const RegionTagType* const waveTags = subTags + tagBase + waveBase;
                const bool vecAligned =
                    (sizeof(RegionTagType) == 4) &&
                    ((reinterpret_cast<uintptr_t>(waveTags) & 15u) == 0u);

                if (threadIdx.x == 0) {
                    evictCount = 0u;
                }
                __syncthreads();

                // Stage 1A: On a clean-empty shard, the first 50% of capacity lands almost
                // entirely in primary buckets without checking b2 or overflowing.
                const uint32_t fastEnd =
                    (filterEmpty && waveBase == 0u) ? min(waveCount & ~31u, shardSlots / 2u) : 0u;
                if (fastEnd > 0u) {
                    if (vecAligned) {
                        const uint32_t fastVecs = fastEnd / 4u;
                        const auto* const vTags = reinterpret_cast<const uint4*>(waveTags);
                        for (uint32_t vBase = 0; vBase < fastVecs; vBase += shardThreads) {
                            const uint32_t v = vBase + threadIdx.x;
                            uint32_t ok4 = 0u;
                            if (v < fastVecs) {
                                const uint4 q = vTags[v];
                                const RegionTagType es[4] = {
                                    static_cast<RegionTagType>(q.x),
                                    static_cast<RegionTagType>(q.y),
                                    static_cast<RegionTagType>(q.z),
                                    static_cast<RegionTagType>(q.w),
                                };
                                _Pragma("unroll")
                                for (uint32_t k = 0; k < 4u; ++k) {
                                    const uint32_t b1 =
                                        static_cast<uint32_t>(es[k] >> Config::bitsPerTag) &
                                        shardBucketMask;
                                    const auto fp =
                                        static_cast<TagType>(es[k] & FilterType::fpMask);
                                    const uint32_t pos = incSlotCount(b1);
                                    if (pos < slotsPerBucket) {
                                        smemTags[b1 * slotsPerBucket + pos] = fp;
                                        ok4 |= 1u << k;
                                    }
                                }
                            }
                            uint32_t w32 = ok4 << ((lane & 7u) * 4u);
                            w32 |= __shfl_xor_sync(0xffffffffu, w32, 1u);
                            w32 |= __shfl_xor_sync(0xffffffffu, w32, 2u);
                            w32 |= __shfl_xor_sync(0xffffffffu, w32, 4u);
                            if ((lane & 7u) == 0u && v < fastVecs) {
                                placedBits[(v * 4u) >> 5] = w32;
                            }
                        }
                    } else {
                        for (uint32_t j = threadIdx.x; j < fastEnd; j += shardThreads) {
                            const auto entry = waveTags[j];
                            const uint32_t b1 =
                                static_cast<uint32_t>(entry >> Config::bitsPerTag) &
                                shardBucketMask;
                            const auto fp = static_cast<TagType>(entry & FilterType::fpMask);
                            bool ok = false;
                            const uint32_t pos = incSlotCount(b1);
                            if (pos < slotsPerBucket) {
                                smemTags[b1 * slotsPerBucket + pos] = fp;
                                ok = true;
                            }
                            const uint32_t bits = __ballot_sync(0xffffffffu, ok);
                            if (lane == 0) {
                                placedBits[j >> 5] = bits;
                            }
                        }
                    }
                    __syncthreads();
                }

                // Stage 1B: Thresholded Power-of-Two-Choices placement balances bucket loads in
                // SMEM and minimizes Phase 3 eviction volume.
                const uint32_t p2cVecEnd = vecAligned ? (waveCount & ~31u) : fastEnd;
                if (p2cVecEnd > fastEnd) {
                    const uint32_t vStart = fastEnd / 4u;
                    const uint32_t vEnd = p2cVecEnd / 4u;
                    const auto* const vTags = reinterpret_cast<const uint4*>(waveTags);
                    for (uint32_t vBase = vStart; vBase < vEnd; vBase += shardThreads) {
                        const uint32_t v = vBase + threadIdx.x;
                        uint32_t ok4 = 0u;
                        if (v < vEnd) {
                            const uint4 q = vTags[v];
                            const RegionTagType es[4] = {
                                static_cast<RegionTagType>(q.x),
                                static_cast<RegionTagType>(q.y),
                                static_cast<RegionTagType>(q.z),
                                static_cast<RegionTagType>(q.w),
                            };
                            _Pragma("unroll")
                            for (uint32_t k = 0; k < 4u; ++k) {
                                if (placeKeyP2C(v * 4u + k, es[k])) {
                                    ok4 |= 1u << k;
                                }
                            }
                        }
                        uint32_t w32 = ok4 << ((lane & 7u) * 4u);
                        w32 |= __shfl_xor_sync(0xffffffffu, w32, 1u);
                        w32 |= __shfl_xor_sync(0xffffffffu, w32, 2u);
                        w32 |= __shfl_xor_sync(0xffffffffu, w32, 4u);
                        if ((lane & 7u) == 0u && v < vEnd) {
                            placedBits[(v * 4u) >> 5] = w32;
                        }
                    }
                }
                const uint32_t tailStart = p2cVecEnd;
                const uint32_t tailPadded = waveWords * 32u;
                for (uint32_t j = tailStart + threadIdx.x; j < tailPadded; j += shardThreads) {
                    bool ok = false;
                    if (j < waveCount) {
                        ok = placeKeyP2C(j, waveTags[j]);
                    }
                    const uint32_t bits = __ballot_sync(0xffffffffu, ok);
                    if (lane == 0) {
                        placedBits[j >> 5] = bits;
                    }
                }

                // Retry any rare Stage 1A misses in their alternate bucket.
                const uint32_t fastWords = fastEnd / 32u;
                for (uint32_t w = threadIdx.x; w < fastWords; w += shardThreads) {
                    uint32_t word = placedBits[w];
                    uint32_t unplaced = ~word;
                    if (unplaced == 0u) {
                        continue;
                    }
                    while (unplaced != 0u) {
                        const uint32_t bit = static_cast<uint32_t>(__ffs(unplaced) - 1);
                        unplaced &= unplaced - 1u;
                        const uint32_t j = w * 32u + bit;
                        const auto entry = waveTags[j];
                        const uint32_t b1 =
                            static_cast<uint32_t>(entry >> Config::bitsPerTag) & shardBucketMask;
                        const auto fp = static_cast<TagType>(entry & FilterType::fpMask);
                        markOverflowSmem(b1, fp);
                        const uint32_t b2 = AltPolicy::getAlternateLocalBucket(b1, fp);
                        bool ok = false;
                        if (getSlotCount(b2) < slotsPerBucket) {
                            const uint32_t pos = incSlotCount(b2);
                            if (pos < slotsPerBucket) {
                                smemTags[b2 * slotsPerBucket + pos] = fp;
                                ok = true;
                            }
                        }
                        if (ok) {
                            word |= 1u << bit;
                        } else {
                            const uint32_t qPos = atomicAdd(&evictCount, 1u);
                            if (qPos < shardMaxEvictQueue) {
                                evictQueue[qPos] = static_cast<uint16_t>(j);
                            }
                        }
                    }
                    placedBits[w] = word;
                }
                __syncthreads();

                clampAllSlotCounts();
                __syncthreads();

                // Phase 3: Lock-free SMEM BFS eviction.
                const uint32_t queued = evictCount;
                if (queued > 0u) {
                    if (queued <= shardMaxEvictQueue) {
                        runEvictBatch(waveBase, queued);
                        __syncthreads();
                    } else {
                        for (uint32_t wStart = 0; wStart < waveWords; wStart += 64u) {
                            if (threadIdx.x == 0) {
                                evictCount = 0u;
                            }
                            __syncthreads();
                            const uint32_t wEnd = min(waveWords, wStart + 64u);
                            for (uint32_t w = wStart + threadIdx.x; w < wEnd; w += shardThreads) {
                                const uint32_t rem = waveCount - w * 32u;
                                const uint32_t validMask =
                                    rem >= 32u ? 0xffffffffu : ((1u << rem) - 1u);
                                uint32_t unplaced = (~placedBits[w]) & validMask;
                                while (unplaced != 0u) {
                                    const uint32_t bit = static_cast<uint32_t>(__ffs(unplaced) - 1);
                                    unplaced &= unplaced - 1u;
                                    const uint32_t qPos = atomicAdd(&evictCount, 1u);
                                    evictQueue[qPos] = static_cast<uint16_t>(w * 32u + bit);
                                }
                            }
                            __syncthreads();
                            if (evictCount > 0u) {
                                runEvictBatch(waveBase, evictCount);
                                __syncthreads();
                            }
                        }
                    }
                }

                for (uint32_t w = threadIdx.x; w < waveWords; w += shardThreads) {
                    const uint32_t bits = placedBits[w];
                    totalInserted += __popc(bits);
                    if (subResults != nullptr) {
                        subResults[(tagBase + waveBase) / 32u + w] = bits;
                    }
                }
                __syncthreads();
            }

            // Merge overflow bits into slot MSBs and stream 64 KiB shard back to global memory.
            // Generic over any bucketSize and bitsPerTag (8/16/32) via 128-bit SMEM loads + stores.
            auto* const gOut = reinterpret_cast<uint4*>(globalBuckets);
            constexpr uint32_t tagsPerVec4 = 4u * tagsPerWord32;
            for (uint32_t v = threadIdx.x; v < 4096u; v += shardThreads) {
                const uint32_t slotBase = v * tagsPerVec4;
                const uint32_t ovBits =
                    (overflowWords[slotBase >> 5] >> (slotBase & 31u)) &
                    (tagsPerVec4 == 32u ? 0xffffffffu : ((1u << tagsPerVec4) - 1u));
                const uint4 inV = smemRaw[v];
                uint32_t outW[4] = {inV.x, inV.y, inV.z, inV.w};
                _Pragma("unroll")
                for (uint32_t k = 0; k < 4u; ++k) {
                    uint32_t w32 = outW[k];
                    _Pragma("unroll")
                    for (uint32_t s32 = 0; s32 < tagsPerWord32; ++s32) {
                        const uint32_t ovBit = (ovBits >> (k * tagsPerWord32 + s32)) & 1u;
                        w32 |= ovBit << (s32 * bitsPerTag + bitsPerTag - 1u);
                    }
                    outW[k] = w32;
                }
                gOut[v] = make_uint4(outW[0], outW[1], outW[2], outW[3]);
            }

            const int32_t blockSum = BlockReduce(reduceStorage).Sum(totalInserted);
            if (threadIdx.x == 0 && blockSum > 0) {
                filter->d_numOccupied->fetch_add(blockSum, cuda::memory_order_relaxed);
            }
        }
    }
}

template <typename Config>
__global__ void __launch_bounds__(128, 4) subGatherKernel(
    const uint16_t* subKeyRun,
    const uint32_t* subRunSlot,
    const uint32_t* subResults,
    const uint32_t* regionCounts,
    RegionLayout layout,
    uint32_t rStart,
    uint32_t tilesPerRegion,
    uint32_t numSub,
    uint32_t regionSubCap,
    uint32_t* results
) {
    if (regionCounts[layout.numRegions] != 0) {
        return;
    }
    const uint32_t rRel = blockIdx.x / tilesPerRegion;
    const uint32_t tile = blockIdx.x % tilesPerRegion;
    const uint32_t r = rStart + rRel;
    const uint32_t count = min(regionCounts[r], layout.capacity);

    constexpr uint32_t wordsPerTile = subScatterTileSize / 32u;
    const uint32_t wStart = tile * wordsPerTile;
    const uint32_t totalWords = SDIV(count, 32u);
    if (wStart >= totalWords) {
        return;
    }
    const uint32_t wEnd = min(totalWords, wStart + wordsPerTile);

    __shared__ uint32_t runBase[32];
    if (threadIdx.x < numSub) {
        runBase[threadIdx.x] =
            subRunSlot[(static_cast<size_t>(rRel) * tilesPerRegion + tile) * numSub + threadIdx.x];
    }
    __syncthreads();

    const size_t keyBase = static_cast<size_t>(rRel) * layout.capacity;
    const size_t subBase = static_cast<size_t>(rRel) * regionSubCap;
    const size_t resWordBase = (static_cast<size_t>(r) * layout.capacity) / 32u;
    const uint32_t lane = threadIdx.x & 31u;

    const uint32_t tileStart = tile * subScatterTileSize;
    const bool fullTile = (tileStart + subScatterTileSize <= count) &&
                          ((reinterpret_cast<uintptr_t>(subKeyRun + keyBase + tileStart) & 7u) == 0u);
    if (fullTile) {
        const auto* const vRun = reinterpret_cast<const uint2*>(subKeyRun + keyBase + tileStart);
        // 1024 keys = 256 uint2s -> 2 iterations across 128 threads, 4 keys per thread.
        _Pragma("unroll")
        for (uint32_t iter = 0; iter < 2u; ++iter) {
            const uint32_t vIdx = iter * 128u + threadIdx.x;
            const uint2 q = vRun[vIdx];
            const uint32_t c[4] = {
                q.x & 0xffffu,
                q.x >> 16,
                q.y & 0xffffu,
                q.y >> 16,
            };
            uint32_t ok4 = 0u;
            _Pragma("unroll")
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t pos = runBase[c[k] >> 10] + (c[k] & 0x3ffu);
                if (((subResults[(subBase + pos) >> 5] >> (pos & 31u)) & 1u) != 0u) {
                    ok4 |= 1u << k;
                }
            }
            uint32_t w32 = ok4 << ((lane & 7u) * 4u);
            w32 |= __shfl_xor_sync(0xffffffffu, w32, 1u);
            w32 |= __shfl_xor_sync(0xffffffffu, w32, 2u);
            w32 |= __shfl_xor_sync(0xffffffffu, w32, 4u);
            if ((lane & 7u) == 0u) {
                results[resWordBase + wStart + (vIdx >> 3)] = w32;
            }
        }
        return;
    }

    for (uint32_t w = wStart + (threadIdx.x >> 5); w < wEnd; w += (blockDim.x >> 5)) {
        const uint32_t j = w * 32u + lane;
        bool hit = false;
        if (j < count) {
            const uint32_t code = subKeyRun[keyBase + j];
            const uint32_t pos = runBase[code >> 10] + (code & 0x3ffu);
            hit = ((subResults[(subBase + pos) >> 5] >> (pos & 31u)) & 1u) != 0;
        }
        const uint32_t bits = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) {
            results[resWordBase + w] = bits;
        }
    }
}

}  // namespace detail

}  // namespace cuckoogpu
