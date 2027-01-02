#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "common/topk_core.h"
#include "rocm_kernels/config.h"
#include "rocm_kernels/kernel.h"

namespace topk_select_rocm {

using deep_select_common::asc_key_to_bf16;
using deep_select_common::asc_key_to_fp32;
using deep_select_common::bf16_to_asc_key;
using deep_select_common::ceil_div_u32;
using deep_select_common::fp32_to_asc_key;
using deep_select_common::is_bf16_nan;
using deep_select_common::is_fp32_nan;
using deep_select_common::kNanSentinelIndex;
using deep_select_common::PageRange;
using deep_select_common::ShufflePagePerm;

template <bool IS_FP32>
struct ValueCodec;

template <>
struct ValueCodec<false> {
    using RawT = uint16_t;
    using StoredKeyT = uint16_t;
    __device__ __forceinline__ static bool is_nan(uint16_t bits) { return is_bf16_nan(bits); }
    __device__ __forceinline__ static uint32_t to_key(uint16_t bits) { return bf16_to_asc_key(bits); }
    __device__ __forceinline__ static uint16_t from_key(uint32_t key) {
        return asc_key_to_bf16(static_cast<uint16_t>(key));
    }
    __device__ __forceinline__ static uint16_t oob_bits(const TopkSelectArgs& args) {
        return args.value_oob_fill_bits;
    }
};

template <>
struct ValueCodec<true> {
    using RawT = uint32_t;
    using StoredKeyT = uint32_t;
    __device__ __forceinline__ static bool is_nan(uint32_t bits) { return is_fp32_nan(bits); }
    __device__ __forceinline__ static uint32_t to_key(uint32_t bits) { return fp32_to_asc_key(bits); }
    __device__ __forceinline__ static uint32_t from_key(uint32_t key) { return asc_key_to_fp32(key); }
    __device__ __forceinline__ static uint32_t oob_bits(const TopkSelectArgs& args) {
        return deep_select_common::f32_as_u32(args.value_oob_fill_value);
    }
};

__device__ __forceinline__ uint32_t next_pow2_u32(uint32_t x) {
    uint32_t p = 1u;
    while (p < x) {
        p <<= 1u;
    }
    return p;
}

template <typename T>
__device__ __forceinline__ void swap_lds(T& a, T& b) {
    T tmp = a;
    a = b;
    b = tmp;
}

// Compute exclusive prefix sum of `val` over Wave64 lanes via ballot + popcll.
__device__ __forceinline__ uint32_t wave64_excl_scan_bool(bool pred, uint32_t& wave_total) {
    const uint64_t mask = __ballot(pred);
    const uint32_t lane = threadIdx.x & (kWaveSize - 1u);
    const uint64_t lower_mask = (lane == 0u) ? 0ULL : ((1ULL << lane) - 1ULL);
    wave_total = static_cast<uint32_t>(__popcll(mask));
    return static_cast<uint32_t>(__popcll(mask & lower_mask));
}

// Compute exclusive prefix sum of non-negative uint32 counts across Wave64 (1 atomicAdd per wave!).
__device__ __forceinline__ uint32_t wave64_excl_scan_u32(uint32_t val, uint32_t& wave_total) {
    const uint32_t lane = threadIdx.x & (kWaveSize - 1u);
    uint32_t x = val;
    #pragma unroll
    for (uint32_t delta = 1u; delta < kWaveSize; delta <<= 1u) {
        const uint32_t n = __shfl_up(x, delta, static_cast<int>(kWaveSize));
        if (lane >= delta) {
            x += n;
        }
    }
    wave_total = __shfl(x, static_cast<int>(kWaveSize - 1u), static_cast<int>(kWaveSize));
    return x - val;
}

// Block-wide radix select over `count` monotone ascending keys in `cand_keys`.
// v7 CDNA3 optimizations:
//   - 2-round Wave64 leader coalescing collapses 64x same-bin LDS atomicAdd bank collisions
//     on Pass 0 (BF16/FP32 exponent bytes) down to 2 atomics per wave (0 extra LDS).
//   - Parallel 256-thread hierarchical Wave64 descending prefix scan replaces Thread-0's
//     256-step sequential loop (30 cycles vs ~2500 cycles).
template <typename StoredKeyT, uint32_t kPasses>
__device__ uint32_t block_radix_select_lds(
    const StoredKeyT* __restrict__ cand_keys,
    uint32_t count,
    uint32_t k,
    uint32_t* __restrict__ hist,
    uint32_t* __restrict__ wave_totals,
    uint32_t* __restrict__ shared_scalars,
    uint32_t& out_equal_limit
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWaveSize - 1u);
    const uint32_t wave = tid >> 6u;
    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t remaining_k = k;

    for (uint32_t pass = 0u; pass < kPasses; ++pass) {
        const uint32_t shift = (kPasses - 1u - pass) * 8u;
        hist[tid] = 0u;
        __syncthreads();

        for (uint32_t base = 0u; base < count; base += kBlockThreads) {
            const uint32_t i = base + tid;
            bool active = false;
            uint32_t bin = 0u;
            if (i < count) {
                const uint32_t key = static_cast<uint32_t>(cand_keys[i]);
                if ((key & prefix_mask) == prefix) {
                    bin = (key >> shift) & 0xFFu;
                    active = true;
                }
            }
            // 2-round Wave64 bin coalescing (collapses Pass-0 exponent bank storms cleanly).
            #pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint64_t act_mask = __ballot(active);
                if (act_mask == 0ULL) {
                    break;
                }
                const int leader = __ffsll(static_cast<long long>(act_mask)) - 1;
                const uint32_t target_bin = __shfl(bin, leader, static_cast<int>(kWaveSize));
                const uint64_t match = __ballot(active && bin == target_bin);
                if (static_cast<int>(lane) == leader) {
                    atomicAdd(&hist[target_bin], static_cast<uint32_t>(__popcll(match)));
                }
                if (active && bin == target_bin) {
                    active = false;
                }
            }
            if (active) {
                atomicAdd(&hist[bin], 1u);
            }
        }
        __syncthreads();

        // Parallel 256-thread descending prefix sum over hist[255..0] (4x Wave64).
        const uint32_t desc_bin = 255u - tid;
        const uint32_t my_cnt = hist[desc_bin];
        uint32_t my_wave_sum = 0u;
        const uint32_t wave_excl = wave64_excl_scan_u32(my_cnt, my_wave_sum);
        if (lane == 0u) {
            wave_totals[wave] = my_wave_sum;
        }
        __syncthreads();

        uint32_t block_offset = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < kNumWaves; ++w) {
            if (w < wave) {
                block_offset += wave_totals[w];
            }
        }
        const uint32_t excl = block_offset + wave_excl;
        const uint32_t incl = excl + my_cnt;
        if (my_cnt > 0u && excl < remaining_k && incl >= remaining_k) {
            shared_scalars[0] = desc_bin;
            shared_scalars[1] = remaining_k - excl;
        }
        __syncthreads();

        prefix |= (shared_scalars[0] << shift);
        prefix_mask |= (0xFFu << shift);
        remaining_k = shared_scalars[1];
    }

    out_equal_limit = remaining_k;
    return prefix;
}

// Compact `cand_keys/cand_idx` [0, count) down to exact `k` elements using exact (pivot, equal_limit).
// In-place safe: each thread loads its kept (key, idx) into registers before any overwrite.
template <typename StoredKeyT, uint32_t MAX_TOPK>
__device__ void block_compact_candidates_lds(
    StoredKeyT* __restrict__ cand_keys,
    uint32_t* __restrict__ cand_idx,
    uint16_t* __restrict__ keep_pos,
    uint32_t* __restrict__ wave_counts,
    uint32_t count,
    uint32_t k,
    uint32_t pivot,
    uint32_t equal_limit,
    uint32_t* __restrict__ shared_eq_seen,
    uint32_t* __restrict__ shared_gt_count
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWaveSize - 1u);
    (void)wave_counts;

    if (tid == 0u) {
        *shared_gt_count = 0u;
        *shared_eq_seen = 0u;
    }
    __syncthreads();

    // Pass 1: keep all strictly greater than pivot first (order-free), recording positions in keep_pos.
    for (uint32_t base = 0u; base < count; base += kBlockThreads) {
        const uint32_t i = base + tid;
        const bool is_gt = (i < count) && (static_cast<uint32_t>(cand_keys[i]) > pivot);
        uint32_t wave_total = 0u;
        const uint32_t local_off = wave64_excl_scan_bool(is_gt, wave_total);
        const uint32_t leader_base =
            (lane == 0u && wave_total > 0u) ? atomicAdd(shared_gt_count, wave_total) : 0u;
        const uint32_t wave_base = __shfl(leader_base, 0, static_cast<int>(kWaveSize));
        if (is_gt) {
            const uint32_t dst = wave_base + local_off;
            if (dst < k) {
                keep_pos[dst] = static_cast<uint16_t>(i);
            }
        }
    }
    __syncthreads();

    const uint32_t gt_total = *shared_gt_count;
    // Pass 2: fill remaining equal_limit slots deterministically with elements == pivot
    // (zero inner-loop __syncthreads(): atomicAdd assigns disjoint slots across all 4 waves).
    if (gt_total < k) {
        const uint32_t need_eq = k - gt_total;
        for (uint32_t base = 0u; base < count; base += kBlockThreads) {
            const uint32_t i = base + tid;
            const bool is_eq = (i < count) && (static_cast<uint32_t>(cand_keys[i]) == pivot);
            if (__ballot(is_eq) != 0ULL) {
                uint32_t wave_total = 0u;
                const uint32_t local_off = wave64_excl_scan_bool(is_eq, wave_total);
                const uint32_t leader_base =
                    (lane == 0u && wave_total > 0u) ? atomicAdd(shared_eq_seen, wave_total) : 0u;
                const uint32_t wave_base = __shfl(leader_base, 0, static_cast<int>(kWaveSize));
                if (is_eq) {
                    const uint32_t eq_rank = wave_base + local_off;
                    if (eq_rank < need_eq && eq_rank < equal_limit) {
                        keep_pos[gt_total + eq_rank] = static_cast<uint16_t>(i);
                    }
                }
            }
        }
    }
    __syncthreads();

    // Register-buffered gather then in-place store (max k/256 = 16 elements/thread -> 32 VGPRs).
    constexpr uint32_t kMaxItemsPerThread = ceil_div_u32(MAX_TOPK, kBlockThreads);
    StoredKeyT saved_key[kMaxItemsPerThread];
    uint32_t saved_idx[kMaxItemsPerThread];
    #pragma unroll
    for (uint32_t it = 0u; it < kMaxItemsPerThread; ++it) {
        const uint32_t slot = tid + it * kBlockThreads;
        if (slot < k) {
            const uint32_t src = keep_pos[slot];
            saved_key[it] = cand_keys[src];
            saved_idx[it] = cand_idx[src];
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t it = 0u; it < kMaxItemsPerThread; ++it) {
        const uint32_t slot = tid + it * kBlockThreads;
        if (slot < k) {
            cand_keys[slot] = saved_key[it];
            cand_idx[slot] = saved_idx[it];
        }
    }
    __syncthreads();
}

// Parallel bitonic sort in LDS for up to MAX_TOPK (<= 4096) entries.
// SORT_BY_VALUE=true sorts descending by key; SORT_BY_VALUE=false sorts ascending by idx.
// Elements in [sort_len, n_pow2) must be pre-padded with sentinels that sort strictly last.
template <typename StoredKeyT, bool SORT_BY_VALUE>
__device__ void block_bitonic_sort_lds(
    StoredKeyT* __restrict__ keys,
    uint32_t* __restrict__ idxs,
    uint32_t n_pow2
) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t size = 2u; size <= n_pow2; size <<= 1u) {
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            const uint32_t pairs = n_pow2 >> 1u;
            for (uint32_t p = tid; p < pairs; p += kBlockThreads) {
                const uint32_t lo = ((p / stride) * (stride << 1u)) + (p % stride);
                const uint32_t hi = lo + stride;
                const bool dir_asc = ((lo & size) == 0u);
                bool should_swap = false;
                if constexpr (SORT_BY_VALUE) {
                    const uint32_t ka = static_cast<uint32_t>(keys[lo]);
                    const uint32_t kb = static_cast<uint32_t>(keys[hi]);
                    // Descending by key; ties broken ascending by index for determinism.
                    const bool gt = (ka > kb) || (ka == kb && idxs[lo] < idxs[hi]);
                    const bool lt = (ka < kb) || (ka == kb && idxs[lo] > idxs[hi]);
                    should_swap = dir_asc ? lt : gt;
                } else {
                    const uint32_t ia = idxs[lo];
                    const uint32_t ib = idxs[hi];
                    should_swap = dir_asc ? (ia > ib) : (ia < ib);
                }
                if (should_swap) {
                    swap_lds(keys[lo], keys[hi]);
                    swap_lds(idxs[lo], idxs[hi]);
                }
            }
            __syncthreads();
        }
    }
}

template <Config CONFIG>
__global__ __launch_bounds__(kBlockThreads)
void topk_select_rocm_kernel(const TopkSelectArgs args) {
    using Params = TierParams<CONFIG.MAX_TOPK, CONFIG.IS_FP32>;
    using Codec = ValueCodec<CONFIG.IS_FP32>;
    using RawT = typename Codec::RawT;
    using StoredKeyT = typename Codec::StoredKeyT;
    using OutIdxT = typename std::conditional<CONFIG.OUT_IDX_INT64, int64_t, int32_t>::type;

    constexpr uint32_t kPasses = CONFIG.IS_FP32 ? 4u : 2u;

    __shared__ StoredKeyT s_cand_keys[Params::CAND_CAP];
    __shared__ uint32_t s_cand_idx[Params::CAND_CAP];
    __shared__ uint16_t s_keep_pos[CONFIG.MAX_TOPK];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wave_off[kNumWaves];
    (void)s_wave_off;
    __shared__ uint32_t s_scalars[8];  // [0,1] radix scratch, [2] cand_count, [3] thr_key, [4] eq_seen, [5] gt_cnt, [6] has_nan

    const uint32_t row_idx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWaveSize - 1u);

    const uint32_t raw_valid_len =
        (args.end_ptr == nullptr) ? args.vocab_size : static_cast<uint32_t>(args.end_ptr[row_idx]);
    const uint32_t valid_len = (raw_valid_len < args.vocab_size) ? raw_valid_len : args.vocab_size;
    const uint32_t topk = args.topk;
    const int32_t idx_offset = (args.output_idx_offset == nullptr) ? 0 : args.output_idx_offset[row_idx];
    const RawT* row_in = reinterpret_cast<const RawT*>(args.input) +
                         static_cast<uint64_t>(row_idx) * args.stride_input_batch;
    RawT* row_out_val = CONFIG.RETURN_VALUE
                            ? (reinterpret_cast<RawT*>(args.output_value) +
                               static_cast<uint64_t>(row_idx) * args.stride_output_value_batch)
                            : nullptr;
    OutIdxT* row_out_idx = reinterpret_cast<OutIdxT*>(args.output_index) +
                           static_cast<uint64_t>(row_idx) * args.stride_output_index_batch;

    if (tid == 0u) {
        s_scalars[2] = 0u;  // cand_count
        s_scalars[3] = 0u;  // thr_key
        s_scalars[6] = 0u;  // has_nan
    }
    __syncthreads();

    uint32_t local_nan = 0u;

    // ---------------------------------------------------------------------
    // Fast Path 1: short row (valid_len <= topk)
    // ---------------------------------------------------------------------
    if (valid_len <= topk) {
        const uint32_t n_pow2 = CONFIG.SORTED_VALUE ? next_pow2_u32(valid_len > 1u ? valid_len : 1u) : 0u;
        const uint32_t load_lim = CONFIG.SORTED_VALUE ? n_pow2 : valid_len;
        for (uint32_t i = tid; i < load_lim; i += kBlockThreads) {
            if (i < valid_len) {
                const RawT bits = row_in[i];
                if (Codec::is_nan(bits)) {
                    local_nan = 1u;
                }
                s_cand_keys[i] = static_cast<StoredKeyT>(Codec::to_key(bits));
                s_cand_idx[i] = i;
            } else if constexpr (CONFIG.SORTED_VALUE) {
                // Sentinel sorts strictly behind every valid descending key.
                s_cand_keys[i] = 0u;
                s_cand_idx[i] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
        if (__syncthreads_or(local_nan != 0u)) {
            if (args.abort_when_nan_found) {
                if (tid == 0u) {
                    abort();
                }
                return;
            }
            for (uint32_t i = tid; i < topk; i += kBlockThreads) {
                row_out_idx[i] = static_cast<OutIdxT>(kNanSentinelIndex);
            }
            return;
        }
        if constexpr (CONFIG.SORTED_VALUE) {
            if (valid_len > 1u) {
                block_bitonic_sort_lds<StoredKeyT, true>(s_cand_keys, s_cand_idx, n_pow2);
            }
        }
        const RawT fill_val = Codec::oob_bits(args);
        const OutIdxT fill_idx = static_cast<OutIdxT>(args.idx_oob_fill_value);
        for (uint32_t i = tid; i < topk; i += kBlockThreads) {
            if (i < valid_len) {
                if constexpr (CONFIG.RETURN_VALUE) {
                    row_out_val[i] = Codec::from_key(static_cast<uint32_t>(s_cand_keys[i]));
                }
                row_out_idx[i] = static_cast<OutIdxT>(static_cast<int32_t>(s_cand_idx[i]) + idx_offset);
            } else {
                if constexpr (CONFIG.RETURN_VALUE) {
                    row_out_val[i] = fill_val;
                }
                row_out_idx[i] = fill_idx;
            }
        }
        return;
    }

    // ---------------------------------------------------------------------
    // Main Path: randomized-page warmup + Wave64 ballot filter + LDS radix select
    // ---------------------------------------------------------------------
    const uint64_t seed = static_cast<uint64_t>(row_in[0]) ^ (static_cast<uint64_t>(valid_len) * 0x9E3779B97F4A7C15ULL);
    ShufflePagePerm<Params::WARMUP_PAGES, Params::PAGE_SIZE, 128u> perm(valid_len, seed);
    const uint32_t num_pages = perm.num_pages;
    const uint32_t warmup_pages = (num_pages < Params::WARMUP_PAGES) ? num_pages : Params::WARMUP_PAGES;

    // Warmup: load initial sample directly into s_cand_keys/s_cand_idx (always >= topk if valid_len > topk).
    uint32_t cand_count = 0u;
    for (uint32_t lp = 0u; lp < warmup_pages; ++lp) {
        const PageRange pr = perm.get(lp);
        for (uint32_t off = tid; off < pr.len; off += kBlockThreads) {
            const RawT bits = row_in[pr.start + off];
            if (Codec::is_nan(bits)) {
                local_nan = 1u;
            }
            s_cand_keys[cand_count + off] = static_cast<StoredKeyT>(Codec::to_key(bits));
            s_cand_idx[cand_count + off] = pr.start + off;
        }
        cand_count += pr.len;
    }
    if (tid == 0u) {
        s_scalars[2] = cand_count;
    }
    __syncthreads();

    // Ensure initial warmup has enough entries; if tail-split left < topk, keep pulling pages until >= topk.
    uint32_t next_lp = warmup_pages;
    while (cand_count < topk && next_lp < num_pages) {
        const PageRange pr = perm.get(next_lp++);
        for (uint32_t off = tid; off < pr.len; off += kBlockThreads) {
            const RawT bits = row_in[pr.start + off];
            if (Codec::is_nan(bits)) {
                local_nan = 1u;
            }
            s_cand_keys[cand_count + off] = static_cast<StoredKeyT>(Codec::to_key(bits));
            s_cand_idx[cand_count + off] = pr.start + off;
        }
        cand_count += pr.len;
        if (tid == 0u) {
            s_scalars[2] = cand_count;
        }
        __syncthreads();
    }

    // Initial radix select establishes threshold and compacts to exact `topk` candidates.
    uint32_t eq_limit = 0u;
    uint32_t thr_key = block_radix_select_lds<StoredKeyT, kPasses>(
        s_cand_keys, cand_count, topk, s_hist, s_wave_off, s_scalars, eq_limit);
    block_compact_candidates_lds<StoredKeyT, CONFIG.MAX_TOPK>(
        s_cand_keys, s_cand_idx, s_keep_pos, s_wave_off,
        cand_count, topk, thr_key, eq_limit, &s_scalars[4], &s_scalars[5]);
    if (tid == 0u) {
        s_scalars[2] = topk;
        s_scalars[3] = thr_key;
    }
    __syncthreads();

    // Vectorized streaming scan with mathematically sound barrier-free multi-page batching:
    // before each batch, live < CAND_CAP so batch = floor((CAND_CAP - live) / PAGE_SIZE) >= 1
    // pages can scan back-to-back with ZERO inter-page __syncthreads() and 0 overflow risk.
    constexpr uint32_t kElemsPerVec = 16u / sizeof(RawT);  // 8 bf16 or 4 fp32 per uint4
    uint32_t lp = next_lp;
    while (lp < num_pages) {
        const uint32_t live_before = s_scalars[2];
        const uint32_t cur_thr = s_scalars[3];
        const uint32_t room = (live_before < Params::CAND_CAP) ? (Params::CAND_CAP - live_before) : 0u;
        uint32_t batch = room / Params::PAGE_SIZE;
        if (batch == 0u) {
            batch = 1u;
        }
        const uint32_t rem = num_pages - lp;
        if (batch > rem) {
            batch = rem;
        }

        for (uint32_t b = 0u; b < batch; ++b) {
            const PageRange pr = perm.get(lp + b);
            const RawT* page_ptr = row_in + pr.start;
            const bool aligned_16b = ((reinterpret_cast<uintptr_t>(page_ptr) & 15u) == 0u);
            const uint32_t vec_end = aligned_16b ? (pr.len & ~(kElemsPerVec - 1u)) : 0u;

            // 128-bit coalesced uint4 loads on Wave64:
            //   - Evaluates all kElemsPerVec values in registers first into a per-lane bitmask.
            //   - Single wave-uniform __ballot(hit_mask != 0) skips 100% of empty waves.
            //   - When hits exist, ONE wave64_excl_scan_u32 + ONE atomicAdd replaces 4-8 atomics per uint4!
            for (uint32_t chunk = 0u; chunk < vec_end; chunk += kBlockThreads * kElemsPerVec) {
                const uint32_t base = chunk + tid * kElemsPerVec;
                const bool valid_vec = (base < vec_end);
                uint32_t hit_mask = 0u;
                uint32_t keys[kElemsPerVec];
                if (valid_vec) {
                    const uint4 raw_vec = *reinterpret_cast<const uint4*>(page_ptr + base);
                    const RawT* elems = reinterpret_cast<const RawT*>(&raw_vec);
                    #pragma unroll
                    for (uint32_t e = 0u; e < kElemsPerVec; ++e) {
                        const RawT bits = elems[e];
                        const bool is_n = Codec::is_nan(bits);
                        local_nan |= static_cast<uint32_t>(is_n);
                        const uint32_t k = Codec::to_key(bits);
                        keys[e] = k;
                        if (!is_n && k > cur_thr) {
                            hit_mask |= (1u << e);
                        }
                    }
                }
                if (__ballot(hit_mask != 0u) != 0ULL) {
                    const uint32_t lane_hits = static_cast<uint32_t>(__popc(hit_mask));
                    uint32_t wave_total = 0u;
                    const uint32_t local_off = wave64_excl_scan_u32(lane_hits, wave_total);
                    const uint32_t leader_base =
                        (lane == 0u && wave_total > 0u) ? atomicAdd(&s_scalars[2], wave_total) : 0u;
                    uint32_t dst = __shfl(leader_base, 0, static_cast<int>(kWaveSize)) + local_off;
                    while (hit_mask != 0u) {
                        const uint32_t e = static_cast<uint32_t>(__ffs(hit_mask) - 1);
                        hit_mask &= (hit_mask - 1u);
                        if (dst < Params::CAND_CAP) {
                            s_cand_keys[dst] = static_cast<StoredKeyT>(keys[e]);
                            s_cand_idx[dst] = pr.start + base + e;
                        }
                        ++dst;
                    }
                }
            }
            // Scalar tail for unaligned remainder (uniform loop bounds for Wave64 __ballot).
            for (uint32_t chunk = vec_end; chunk < pr.len; chunk += kBlockThreads) {
                const uint32_t off = chunk + tid;
                bool pass = false;
                uint32_t key = 0u;
                if (off < pr.len) {
                    const RawT bits = page_ptr[off];
                    const bool is_n = Codec::is_nan(bits);
                    local_nan |= static_cast<uint32_t>(is_n);
                    key = Codec::to_key(bits);
                    pass = (!is_n) && (key > cur_thr);
                }
                if (__ballot(pass) != 0ULL) {
                    uint32_t wave_total = 0u;
                    const uint32_t local_off = wave64_excl_scan_bool(pass, wave_total);
                    const uint32_t leader_base =
                        (lane == 0u && wave_total > 0u) ? atomicAdd(&s_scalars[2], wave_total) : 0u;
                    const uint32_t wave_base = __shfl(leader_base, 0, static_cast<int>(kWaveSize));
                    if (pass) {
                        const uint32_t dst = wave_base + local_off;
                        if (dst < Params::CAND_CAP) {
                            s_cand_keys[dst] = static_cast<StoredKeyT>(key);
                            s_cand_idx[dst] = pr.start + off;
                        }
                    }
                }
            }
        }
        lp += batch;
        __syncthreads();

        // Compact whenever candidate count crosses trigger (strictly guarantees room for next batch).
        const uint32_t live = s_scalars[2];
        if (live >= Params::COMPACT_TRIGGER) {
            const uint32_t clamped = (live < Params::CAND_CAP) ? live : Params::CAND_CAP;
            uint32_t new_eq = 0u;
            const uint32_t new_thr = block_radix_select_lds<StoredKeyT, kPasses>(
                s_cand_keys, clamped, topk, s_hist, s_wave_off, s_scalars, new_eq);
            block_compact_candidates_lds<StoredKeyT, CONFIG.MAX_TOPK>(
                s_cand_keys, s_cand_idx, s_keep_pos, s_wave_off,
                clamped, topk, new_thr, new_eq, &s_scalars[4], &s_scalars[5]);
            if (tid == 0u) {
                s_scalars[2] = topk;
                s_scalars[3] = new_thr;
            }
            __syncthreads();
        }
    }

    // Check NaN across entire row before final emission.
    if (__syncthreads_or(local_nan != 0u)) {
        if (args.abort_when_nan_found) {
            if (tid == 0u) {
                abort();
            }
            return;
        }
        for (uint32_t i = tid; i < topk; i += kBlockThreads) {
            row_out_idx[i] = static_cast<OutIdxT>(kNanSentinelIndex);
        }
        return;
    }

    // Final compaction if extra candidates remain above topk.
    const uint32_t final_live = s_scalars[2];
    if (final_live > topk) {
        const uint32_t clamped = (final_live < Params::CAND_CAP) ? final_live : Params::CAND_CAP;
        uint32_t final_eq = 0u;
        const uint32_t final_thr = block_radix_select_lds<StoredKeyT, kPasses>(
            s_cand_keys, clamped, topk, s_hist, s_wave_off, s_scalars, final_eq);
        block_compact_candidates_lds<StoredKeyT, CONFIG.MAX_TOPK>(
            s_cand_keys, s_cand_idx, s_keep_pos, s_wave_off,
            clamped, topk, final_thr, final_eq, &s_scalars[4], &s_scalars[5]);
    }

    // Optional deterministic final sort on [0, topk).
    if constexpr ((CONFIG.SORTED_VALUE || CONFIG.SORTED_INDEX) && CONFIG.MAX_TOPK > 1u) {
        if (topk > 1u) {
            const uint32_t n_pow2 = next_pow2_u32(topk);
            for (uint32_t i = topk + tid; i < n_pow2; i += kBlockThreads) {
                s_cand_keys[i] = 0u;
                s_cand_idx[i] = 0xFFFFFFFFu;
            }
            __syncthreads();
            block_bitonic_sort_lds<StoredKeyT, CONFIG.SORTED_VALUE>(s_cand_keys, s_cand_idx, n_pow2);
        }
    }

    // Write final outputs with output_idx_offset.
    for (uint32_t i = tid; i < topk; i += kBlockThreads) {
        if constexpr (CONFIG.RETURN_VALUE) {
            row_out_val[i] = Codec::from_key(static_cast<uint32_t>(s_cand_keys[i]));
        }
        row_out_idx[i] = static_cast<OutIdxT>(static_cast<int32_t>(s_cand_idx[i]) + idx_offset);
    }
}

template <Config CONFIG>
void run_topk_select_kernel(const TopkSelectArgs& args) {
    if (args.batch_size == 0u) {
        return;
    }
    const hipStream_t stream = static_cast<hipStream_t>(args.stream);
    hipLaunchKernelGGL(
        topk_select_rocm_kernel<CONFIG>,
        dim3(args.batch_size, 1u, 1u),
        dim3(kBlockThreads, 1u, 1u),
        0,
        stream,
        args);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "DeepSelect ROCm launch failed: %s\n", hipGetErrorString(err));
    }
}

template <bool IS_FP32, bool OUT_IDX_INT64>
static void dispatch_rocm_tier(const TopkSelectArgs& args) {
    const auto launch = [&](auto sv_tag, auto si_tag, auto rv_tag) {
        constexpr bool SV = decltype(sv_tag)::value;
        constexpr bool SI = decltype(si_tag)::value;
        constexpr bool RV = decltype(rv_tag)::value;
        if (args.topk <= 512u) {
            run_topk_select_kernel<Config{512u, IS_FP32, SV, SI, RV, OUT_IDX_INT64}>(args);
        } else if (args.topk <= 1024u) {
            run_topk_select_kernel<Config{1024u, IS_FP32, SV, SI, RV, OUT_IDX_INT64}>(args);
        } else {
            run_topk_select_kernel<Config{4096u, IS_FP32, SV, SI, RV, OUT_IDX_INT64}>(args);
        }
    };

    if constexpr (IS_FP32) {
        if (args.sorted_value) {
            launch(std::true_type{}, std::false_type{}, std::true_type{});
            return;
        }
    }
    if (args.sorted_index) {
        if (args.return_value) {
            launch(std::false_type{}, std::true_type{}, std::true_type{});
        } else {
            launch(std::false_type{}, std::true_type{}, std::false_type{});
        }
    } else {
        if (args.return_value) {
            launch(std::false_type{}, std::false_type{}, std::true_type{});
        } else {
            launch(std::false_type{}, std::false_type{}, std::false_type{});
        }
    }
}

void launch_topk_rocm_dispatch(const TopkSelectArgs& args, bool is_fp32, bool out_idx_i64) {
    if (is_fp32) {
        if (out_idx_i64) {
            dispatch_rocm_tier<true, true>(args);
        } else {
            dispatch_rocm_tier<true, false>(args);
        }
    } else {
        if (out_idx_i64) {
            dispatch_rocm_tier<false, true>(args);
        } else {
            dispatch_rocm_tier<false, false>(args);
        }
    }
}

}  // namespace topk_select_rocm
