// Insert, query, and delete throughput and the false-positive rate of one filter with 16 bits of
// table per slot. Meson builds this source three times: against the pinned baseline revision of
// this library, against the working tree, and, with BENCH_GBBF, against the cuCollections blocked
// Bloom filter.

#include <nvbench/nvbench.cuh>

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#ifdef BENCH_GBBF
    #include <cuco/bloom_filter.cuh>
#else
    #include <cuckoogpu/CuckooFilter.cuh>
#endif

namespace {

constexpr size_t bitsPerSlot = 16;

#ifdef BENCH_GBBF

class Filter {
    using Bloom = cuco::bloom_filter<uint64_t>;
    static constexpr size_t blockBits = Bloom::words_per_block * sizeof(Bloom::word_type) * 8;

   public:
    explicit Filter(size_t capacity) : filter_(cuda::ceil_div(capacity * bitsPerSlot, blockBits)) {
    }

    void clear(cuda::stream_ref stream) {
        filter_.clear(stream);
    }

    void insert(const uint64_t* keys, size_t n, cuda::stream_ref stream) {
        filter_.add(keys, keys + n, stream);
    }

    void contains(const uint64_t* keys, size_t n, bool* out, cuda::stream_ref stream) const {
        filter_.contains(keys, keys + n, out, stream);
    }

    [[nodiscard]] size_t bytes() const {
        return filter_.block_extent() * blockBits / 8;
    }

   private:
    Bloom filter_;
};

#else

class Filter {
    using Config =
        cuckoogpu::Config<uint64_t, bitsPerSlot, 500, 256, 16, cuckoogpu::XorAltBucketPolicy>;

   public:
    explicit Filter(size_t capacity) : filter_(capacity) {
    }

    // The memset runs on the default stream, which nvbench's blocking stream is ordered after.
    void clear(cuda::stream_ref) {
        filter_.clear();
    }

    void insert(const uint64_t* keys, size_t n, cuda::stream_ref stream) {
        filter_.insertMany(keys, n, nullptr, stream.get());
    }

    void contains(const uint64_t* keys, size_t n, bool* out, cuda::stream_ref stream) {
        filter_.containsMany(keys, n, out, stream.get());
    }

    void erase(const uint64_t* keys, size_t n, bool* out, cuda::stream_ref stream) {
        filter_.deleteMany(keys, n, out, stream.get());
    }

    [[nodiscard]] size_t bytes() const {
        return filter_.sizeInBytes();
    }

   private:
    cuckoogpu::Filter<Config> filter_;
};

#endif

constexpr double throughputLoadFactor = 0.95;
// SplitMix64 is a bijection, so keys generated from disjoint index ranges never collide.
constexpr uint64_t negativeFirstIndex = uint64_t{1} << 40;

struct SplitMix {
    uint64_t firstIndex;
    __host__ __device__ uint64_t operator()(uint64_t i) const {
        uint64_t z = i + firstIndex + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

using Keys = thrust::device_vector<uint64_t>;
using Results = thrust::device_vector<bool>;

Keys makeKeys(size_t n, uint64_t firstIndex) {
    Keys keys(n);
    thrust::transform(
        thrust::counting_iterator<uint64_t>(0),
        thrust::counting_iterator<uint64_t>(n),
        keys.begin(),
        SplitMix{firstIndex}
    );
    return keys;
}

const uint64_t* data(const Keys& keys) {
    return thrust::raw_pointer_cast(keys.data());
}

bool* data(Results& results) {
    return thrust::raw_pointer_cast(results.data());
}

size_t countHits(const Results& results) {
    return static_cast<size_t>(thrust::count(results.begin(), results.end(), true));
}

void addValue(nvbench::state& state, const char* name, double value) {
    auto& summary = state.add_summary(name);
    summary.set_string("name", name);
    summary.set_float64("value", value);
}

/// nvbench reports the exception for the state and continues with the next one.
void require(bool ok, const char* what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

cuda::stream_ref setupStream(nvbench::state& state) {
    return cuda::stream_ref{state.get_cuda_stream()};
}

size_t capacityOf(nvbench::state& state) {
    return static_cast<size_t>(state.get_int64("Capacity"));
}

size_t keyCountAt(size_t capacity, double loadFactor) {
    return static_cast<size_t>(static_cast<double>(capacity) * loadFactor);
}

void describe(nvbench::state& state, const Filter& filter, size_t elements) {
    state.add_element_count(elements);
    addValue(state, "Elements", static_cast<double>(elements));
    addValue(state, "Filter Bytes", static_cast<double>(filter.bytes()));
    addValue(
        state,
        "L2 Bytes",
        static_cast<double>(
            setupStream(state).device().attribute(cuda::device_attributes::l2_cache_size)
        )
    );
}

void insert(nvbench::state& state) {
    const size_t capacity = capacityOf(state);
    const size_t n = keyCountAt(capacity, throughputLoadFactor);
    const Keys keys = makeKeys(n, 0);
    Results found(n);
    Filter filter(capacity);
    describe(state, filter, n);

    state.exec(
        nvbench::exec_tag::sync | nvbench::exec_tag::timer,
        [&](nvbench::launch& launch, auto& timer) {
            const cuda::stream_ref stream{launch.get_stream()};
            filter.clear(stream);
            timer.start();
            filter.insert(data(keys), n, stream);
            timer.stop();
        }
    );

    filter.contains(data(keys), n, data(found), setupStream(state));
    setupStream(state).sync();
    require(countHits(found) == n, "an inserted key is missing");
}

void query_positive(nvbench::state& state) {
    const size_t capacity = capacityOf(state);
    const size_t n = keyCountAt(capacity, throughputLoadFactor);
    const Keys keys = makeKeys(n, 0);
    Results found(n);
    Filter filter(capacity);
    filter.insert(data(keys), n, setupStream(state));
    describe(state, filter, n);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
        filter.contains(data(keys), n, data(found), cuda::stream_ref{launch.get_stream()});
    });

    setupStream(state).sync();
    require(countHits(found) == n, "an inserted key is missing");
}

/// Queries keys that were never inserted and records how many the filter reports as present.
void queryNegatives(nvbench::state& state, size_t capacity, size_t inserted, size_t queries) {
    const Keys keys = makeKeys(inserted, 0);
    const Keys negatives = makeKeys(queries, negativeFirstIndex);
    Results found(queries);
    Filter filter(capacity);
    filter.insert(data(keys), inserted, setupStream(state));
    describe(state, filter, queries);

    state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
        filter.contains(
            data(negatives), queries, data(found), cuda::stream_ref{launch.get_stream()}
        );
    });

    setupStream(state).sync();
    addValue(state, "False Positives", static_cast<double>(countHits(found)));
    addValue(state, "Queries", static_cast<double>(queries));
}

void query_negative(nvbench::state& state) {
    const size_t capacity = capacityOf(state);
    const size_t n = keyCountAt(capacity, throughputLoadFactor);
    queryNegatives(state, capacity, n, n);
}

void false_positive_rate(nvbench::state& state) {
    constexpr size_t capacity = size_t{1} << 24;
    constexpr size_t queries = size_t{1} << 27;
    const size_t inserted = capacity * static_cast<size_t>(state.get_int64("LoadPercent")) / 100;
    queryNegatives(state, capacity, inserted, queries);
}

#ifndef BENCH_GBBF
void erase(nvbench::state& state) {
    const size_t capacity = capacityOf(state);
    const size_t n = keyCountAt(capacity, throughputLoadFactor);
    const Keys keys = makeKeys(n, 0);
    Results deleted(n);
    Filter filter(capacity);
    describe(state, filter, n);

    state.exec(
        nvbench::exec_tag::sync | nvbench::exec_tag::timer,
        [&](nvbench::launch& launch, auto& timer) {
            const cuda::stream_ref stream{launch.get_stream()};
            filter.clear(stream);
            filter.insert(data(keys), n, stream);
            timer.start();
            filter.erase(data(keys), n, data(deleted), stream);
            timer.stop();
        }
    );

    setupStream(state).sync();
    require(countHits(deleted) == n, "an inserted key was not deleted");
}
#endif

const auto capacityExponents = nvbench::range<nvbench::int64_t>(20, 28);

}  // namespace

NVBENCH_BENCH(insert).add_int64_power_of_two_axis("Capacity", capacityExponents);
NVBENCH_BENCH(query_positive).add_int64_power_of_two_axis("Capacity", capacityExponents);
NVBENCH_BENCH(query_negative).add_int64_power_of_two_axis("Capacity", capacityExponents);
#ifndef BENCH_GBBF
NVBENCH_BENCH(erase).set_name("delete").add_int64_power_of_two_axis("Capacity", capacityExponents);
#endif
NVBENCH_BENCH(false_positive_rate)
    .add_int64_axis("LoadPercent", {10, 20, 30, 40, 50, 60, 70, 80, 90, 95});
