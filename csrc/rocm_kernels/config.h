#pragma once

#include <cstdint>

namespace topk_select_rocm {

// Clean-room AMD CDNA3 (gfx942, Wave64, 64 KiB LDS) compile-time configuration.
struct Config {
    uint32_t MAX_TOPK;       // 512, 1024, or 4096
    bool IS_FP32;            // false = bfloat16, true = float32
    bool SORTED_VALUE;       // descending by value (fp32 only)
    bool SORTED_INDEX;       // ascending by row index
    bool RETURN_VALUE;       // write output values tensor
    bool OUT_IDX_INT64;      // false = int32, true = int64
};

inline constexpr uint32_t kWaveSize = 64u;
inline constexpr uint32_t kBlockThreads = 256u;  // 4 Wave64s per workgroup
inline constexpr uint32_t kNumWaves = kBlockThreads / kWaveSize;
inline constexpr uint32_t kLdsBudgetBytes = 64u * 1024u;

template <uint32_t MAX_TOPK, bool IS_FP32>
struct TierParams {
    // Full-wave coalesced page sizes so all 256 threads (4x Wave64) stay 100% active on uint4 loads:
    //   bf16: 256 * 8 = 2048 elems/page; fp32: 256 * 4 = 1024 elems/page.
    static constexpr uint32_t PAGE_SIZE = IS_FP32 ? 1024u : 2048u;
    static constexpr uint32_t BLOCK_SIZE = PAGE_SIZE;
    // Maximize LDS headroom within <= 32 KiB (2 CTAs/CU on CDNA3 64 KiB LDS) so dynamic
    // barrier-free multi-page batching runs 2-3 pages per __syncthreads() with 0 overflow risk.
    static constexpr uint32_t FILTERED_CAP =
        IS_FP32
            ? ((MAX_TOPK == 512u) ? 2112u : ((MAX_TOPK == 1024u) ? 1536u : 1024u))
            : ((MAX_TOPK == 512u) ? 2304u : ((MAX_TOPK == 1024u) ? 1536u : 1024u));
    // Randomized warmup pages before first radix select (4096 bf16 / 3072-4096 fp32 -> sharp initial threshold).
    static constexpr uint32_t WARMUP_PAGES =
        IS_FP32 ? ((MAX_TOPK == 4096u) ? 4u : 3u) : 2u;
    // Guaranteed upper bound on live candidates in LDS (impossible to overflow before compact).
    static constexpr uint32_t CAND_CAP = MAX_TOPK + FILTERED_CAP + PAGE_SIZE;
    static constexpr uint32_t COMPACT_TRIGGER = MAX_TOPK + FILTERED_CAP;

    static_assert(COMPACT_TRIGGER + PAGE_SIZE <= CAND_CAP,
                  "CAND_CAP must fit one full page past COMPACT_TRIGGER");
    static_assert(WARMUP_PAGES * PAGE_SIZE <= CAND_CAP,
                  "CAND_CAP must hold all warmup pages");

    using KeyT = uint32_t;  // monotone ascending IEEE-754 key (bf16 fits in uint16_t)
    using StoredKeyT = typename std::conditional<IS_FP32, uint32_t, uint16_t>::type;

    static constexpr uint32_t kEstimatedLdsBytes =
        CAND_CAP * (sizeof(StoredKeyT) + sizeof(uint32_t)) +
        MAX_TOPK * sizeof(uint16_t) +
        256u * sizeof(uint32_t) +
        kNumWaves * sizeof(uint32_t) +
        128u;
    static_assert(kEstimatedLdsBytes <= kLdsBudgetBytes,
                  "DeepSelect ROCm LDS budget exceeds 64 KiB on CDNA3");
    static_assert(MAX_TOPK > 1024u || kEstimatedLdsBytes <= 32u * 1024u,
                  "MAX_TOPK <= 1024 must stay <= 32 KiB LDS for >= 2 CTAs/CU on CDNA3");
};

}  // namespace topk_select_rocm
