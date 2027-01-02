#pragma once

#include <cstdint>

// Clean-room, hardware-agnostic bitwise ordering, permutation, and filter-bound helpers
// shared by the Ascend 910B/910C (dav-c220) and AMD CDNA3 (gfx942) DeepSelect backends.
// Zero external dependencies; usable in device (HIP / Ascend C) and host C++20 unit tests.

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
#define DS_HD __host__ __device__
#define DS_INLINE __forceinline__
#elif defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define DS_HD __aicore__
#define DS_INLINE inline
#else
#define DS_HD
#define DS_INLINE inline
#endif

namespace deep_select_common {

DS_HD DS_INLINE constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

DS_HD DS_INLINE constexpr uint32_t align_up_u32(uint32_t a, uint32_t align) {
    return ceil_div_u32(a, align) * align;
}

// IEEE-754 total-order monotone unsigned keys:
//   -inf < ... < -0.0 < +0.0 < ... < +inf
// Strictly excludes NaNs (detected explicitly via is_nan_*).
DS_HD DS_INLINE uint16_t bf16_to_asc_key(uint16_t bits) {
    const uint16_t mask = (bits & 0x8000u) ? static_cast<uint16_t>(0xFFFFu)
                                           : static_cast<uint16_t>(0x8000u);
    return static_cast<uint16_t>(bits ^ mask);
}

DS_HD DS_INLINE uint16_t asc_key_to_bf16(uint16_t key) {
    const uint16_t mask = (key & 0x8000u) ? static_cast<uint16_t>(0x8000u)
                                          : static_cast<uint16_t>(0xFFFFu);
    return static_cast<uint16_t>(key ^ mask);
}

DS_HD DS_INLINE bool is_bf16_nan(uint16_t bits) {
    return static_cast<uint16_t>(bits & 0x7FFFu) > static_cast<uint16_t>(0x7F80u);
}

DS_HD DS_INLINE uint32_t fp32_to_asc_key(uint32_t bits) {
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

DS_HD DS_INLINE uint32_t asc_key_to_fp32(uint32_t key) {
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return key ^ mask;
}

DS_HD DS_INLINE bool is_fp32_nan(uint32_t bits) {
    return (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

// Bitwise conversion helpers (avoid strict-aliasing UB and std::bit_cast requirements on older Bisheng).
DS_HD DS_INLINE float u32_as_f32(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v{};
    v.u = bits;
    return v.f;
}

DS_HD DS_INLINE uint32_t f32_as_u32(float f) {
    union {
        float f;
        uint32_t u;
    } v{};
    v.f = f;
    return v.u;
}

DS_HD DS_INLINE float bf16_bits_to_f32(uint16_t bits) {
    return u32_as_f32(static_cast<uint32_t>(bits) << 16);
}

// Compute a conservative float32 filter threshold strictly <= the exact threshold bit pattern
// so a hardware float vector test `!(x < thr_filter)` (including FTZ and NaN) is a 100% sound
// superset of `is_nan(x) || asc_key(x) > asc_key(thr)` before exact scalar bitwise verification.
// Returns `false` if the caller should bypass the vector filter and inspect all elements (e.g. -inf).
DS_HD DS_INLINE bool compute_safe_fp32_filter_bound(uint32_t thr_bits, float& out_filter_f32) {
    const uint32_t abs_bits = thr_bits & 0x7FFFFFFFu;
    // NaN or -inf: pass everything so exact scalar logic preserves full semantics.
    if (abs_bits > 0x7F800000u || thr_bits == 0xFF800000u) {
        out_filter_f32 = u32_as_f32(0xFF800000u);
        return false;
    }
    // +inf: only NaN can beat +inf; FLT_MAX guarantees both +inf and NaN survive (rare).
    if (thr_bits == 0x7F800000u) {
        out_filter_f32 = u32_as_f32(0x7F7FFFFFu);
        return true;
    }
    // Zero or subnormal: drop bound below -FLT_MIN so FTZ flushing cannot cause a false negative.
    if (abs_bits < 0x00800000u) {
        out_filter_f32 = u32_as_f32(0x80800000u);  // -FLT_MIN
        return true;
    }
    // Normal finite value: step down by 16 ULPs in the monotone ascending key space to absorb
    // any minor device rounding discrepancy without sacrificing selectivity.
    const uint32_t key = fp32_to_asc_key(thr_bits);
    const uint32_t safe_key = key > 16u ? (key - 16u) : 0u;
    const uint32_t safe_bits = asc_key_to_fp32(safe_key);
    if ((safe_bits & 0x7FFFFFFFu) > 0x7F800000u || safe_bits == 0xFF800000u) {
        out_filter_f32 = u32_as_f32(0xFF800000u);
        return false;
    }
    out_filter_f32 = u32_as_f32(safe_bits);
    return true;
}

DS_HD DS_INLINE bool compute_safe_bf16_filter_bound(uint16_t thr_bits, float& out_filter_f32) {
    return compute_safe_fp32_filter_bound(static_cast<uint32_t>(thr_bits) << 16, out_filter_f32);
}

struct PageRange {
    uint32_t start;
    uint32_t len;
};

// Bijective pseudo-random page permutation for unbiased warmup sampling (public DeepSelect algorithm).
// Matches the prime-affine + reflection structure; requires max_pages < 65521 (holds up to 128M elems at P=2048).
template <uint32_t NUM_WARMUP_PAGES, uint32_t PAGE_SIZE, uint32_t TAIL_ALIGN>
struct ShufflePagePerm {
    uint32_t valid_len;
    uint32_t num_pages;
    uint32_t size;
    uint32_t seed0;
    uint32_t seed1;

    DS_HD ShufflePagePerm(uint32_t valid_len_, uint64_t seed)
        : valid_len(valid_len_),
          num_pages(ceil_div_u32(valid_len_, PAGE_SIZE)),
          size(num_pages > 2u ? (num_pages - 2u) : 0u),
          seed0(static_cast<uint32_t>(seed & 0xFFFFu)),
          seed1(size > 0u ? (static_cast<uint32_t>((seed >> 16) & 0xFFFFu) % size) : 0u) {}

    DS_HD DS_INLINE uint32_t reflect(uint32_t value, uint32_t pivot) const {
        return value <= pivot ? (pivot - value) : (size + pivot - value);
    }

    DS_HD DS_INLINE PageRange get(uint32_t logical_page) const {
        if (num_pages <= 1u) {
            return {0u, valid_len};
        }
        // Short input: visit pages sequentially (no shuffle gap).
        if (num_pages <= NUM_WARMUP_PAGES + 1u || size == 0u) {
            const uint32_t start = logical_page * PAGE_SIZE;
            const uint32_t len = (start + PAGE_SIZE <= valid_len) ? PAGE_SIZE : (valid_len - start);
            return {start, len};
        }
        // Split tail cleanly at TAIL_ALIGN so the last partial page is always aligned and visited
        // without out-of-bounds DMA. Because num_pages >= NUM_WARMUP_PAGES + 2:
        //   pages [0, num_pages - 2) are full PAGE_SIZE pages shuffled bijectively;
        //   last tail segment [last_start, valid_len) sits at logical_page == NUM_WARMUP_PAGES - 1;
        //   penultimate segment [(num_pages-2)*PAGE_SIZE, last_start) sits at logical_page == num_pages - 1.
        const uint32_t last_start = align_up_u32(valid_len - PAGE_SIZE, TAIL_ALIGN);
        if (logical_page == NUM_WARMUP_PAGES - 1u) {
            return {last_start, valid_len - last_start};
        }
        if (logical_page == num_pages - 1u) {
            const uint32_t pen_start = (num_pages - 2u) * PAGE_SIZE;
            return {pen_start, last_start - pen_start};
        }
        // Remaining logical IDs map bijectively onto [0, size).
        uint32_t v = logical_page < (NUM_WARMUP_PAGES - 1u) ? logical_page : (logical_page - 1u);
        v = (v * 65537u + seed0) % size;
        v = reflect(v, seed1);
        const uint32_t phys_page = (v * 65521u + seed1) % size;
        return {phys_page * PAGE_SIZE, PAGE_SIZE};
    }
};

// Exact total-order NaN-aware sentinel value matching DeepSelect's Ascend contract.
inline constexpr int32_t kNanSentinelIndex = 0x3F3F3F3F;

// Host-side CPU reference for exact bitwise radix compaction (reused by C++20 unit tests).
// Given `count` candidates (keys strictly monotone ascending uint32_t, no NaNs in valid entries),
// selects the exact k-th largest key and equal_limit (number of elements equal to pivot to keep).
template <typename KeyT>
DS_HD DS_INLINE uint32_t cpu_or_scalar_radix_select(
    const KeyT* keys,
    uint32_t count,
    uint32_t k,
    uint32_t* hist_256,
    uint32_t& out_equal_limit
) {
    constexpr uint32_t kPasses = sizeof(KeyT);
    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t remaining_k = k;

    for (uint32_t p = 0u; p < kPasses; ++p) {
        const uint32_t shift = (kPasses - 1u - p) * 8u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            hist_256[b] = 0u;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t key = static_cast<uint32_t>(keys[i]);
            if ((key & prefix_mask) == prefix) {
                ++hist_256[(key >> shift) & 0xFFu];
            }
        }
        // Scan descending from 255 down to 0 to find the bucket containing remaining_k.
        uint32_t chosen = 0u;
        uint32_t cum = 0u;
        for (int32_t b = 255; b >= 0; --b) {
            const uint32_t c = hist_256[b];
            if (cum + c >= remaining_k) {
                chosen = static_cast<uint32_t>(b);
                remaining_k -= cum;
                break;
            }
            cum += c;
        }
        prefix |= (chosen << shift);
        prefix_mask |= (0xFFu << shift);
    }
    out_equal_limit = remaining_k;
    return prefix;
}

}  // namespace deep_select_common
