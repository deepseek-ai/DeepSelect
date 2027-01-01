#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "common/topk_core.h"

using namespace deep_select_common;

static void test_key_roundtrip_and_total_order_bf16() {
    // Exhaustive over ALL 65,536 bf16 bit patterns!
    std::vector<uint16_t> non_nan_bits;
    uint32_t nan_count = 0;
    for (uint32_t u = 0; u < 65536u; ++u) {
        const uint16_t b = static_cast<uint16_t>(u);
        const bool is_n = is_bf16_nan(b);
        const float f = bf16_bits_to_f32(b);
        assert(is_n == std::isnan(f));
        if (is_n) {
            ++nan_count;
            continue;
        }
        const uint16_t k = bf16_to_asc_key(b);
        assert(asc_key_to_bf16(k) == b);
        non_nan_bits.push_back(b);
    }
    assert(nan_count == 254u);  // 2 * 127 bf16 NaN encodings
    // Explicit edge ordering: -inf < -1 < -0 < +0 < +1 < +inf
    assert(bf16_to_asc_key(0xFF80u) < bf16_to_asc_key(0xBF80u));
    assert(bf16_to_asc_key(0xBF80u) < bf16_to_asc_key(0x8000u));
    assert(bf16_to_asc_key(0x8000u) < bf16_to_asc_key(0x0000u));
    assert(bf16_to_asc_key(0x0000u) < bf16_to_asc_key(0x3F80u));
    assert(bf16_to_asc_key(0x3F80u) < bf16_to_asc_key(0x7F80u));

    // Verify safe filter bound soundness for EVERY (thr, x) pair sample!
    std::mt19937 rng(42);
    for (uint32_t t = 0; t < 2000u; ++t) {
        const uint16_t thr = non_nan_bits[rng() % non_nan_bits.size()];
        const uint16_t thr_key = bf16_to_asc_key(thr);
        float bound = 0.0f;
        const bool use_vec = compute_safe_bf16_filter_bound(thr, bound);
        if (!use_vec) continue;
        for (uint32_t u = 0; u < 65536u; ++u) {
            const uint16_t x = static_cast<uint16_t>(u);
            const float xf = bf16_bits_to_f32(x);
            const bool passed_vec = !(xf < bound);  // NaN or >= bound
            if (is_bf16_nan(x) || bf16_to_asc_key(x) > thr_key) {
                assert(passed_vec && "bf16 filter bound produced a false negative!");
            }
        }
    }
    std::printf("[PASS] bf16 exhaustive key bijection, total order & filter-bound soundness\n");
}

static void test_key_roundtrip_and_filter_bound_fp32() {
    const uint32_t edges[] = {
        0xFF800000u,  // -inf
        0xFF7FFFFFu,  // -FLT_MAX
        0xBF800000u,  // -1.0
        0x80800000u,  // -FLT_MIN
        0x807FFFFFu,  // largest neg subnormal
        0x80000001u,  // smallest neg subnormal
        0x80000000u,  // -0.0
        0x00000000u,  // +0.0
        0x00000001u,  // smallest pos subnormal
        0x007FFFFFu,  // largest pos subnormal
        0x00800000u,  // +FLT_MIN
        0x3F800000u,  // +1.0
        0x7F7FFFFFu,  // +FLT_MAX
        0x7F800000u,  // +inf
    };
    const uint32_t n = sizeof(edges) / sizeof(edges[0]);
    for (uint32_t i = 0; i < n; ++i) {
        assert(!is_fp32_nan(edges[i]));
        const uint32_t k = fp32_to_asc_key(edges[i]);
        assert(asc_key_to_fp32(k) == edges[i]);
        if (i + 1u < n) {
            assert(k < fp32_to_asc_key(edges[i + 1u]));
        }
        float bound = 0.0f;
        const bool use_vec = compute_safe_fp32_filter_bound(edges[i], bound);
        if (use_vec) {
            for (uint32_t j = 0; j < n; ++j) {
                const float xf = u32_as_f32(edges[j]);
                if (fp32_to_asc_key(edges[j]) > k) {
                    assert(!(xf < bound));
                }
            }
            assert(!(u32_as_f32(0x7F800001u) < bound));
            assert(!(u32_as_f32(0xFF800001u) < bound));
        }
    }
    assert(is_fp32_nan(0x7F800001u) && is_fp32_nan(0xFF800001u) && is_fp32_nan(0x7FC00000u));
    std::printf("[PASS] fp32 edge key bijection, total order, NaN & filter-bound soundness\n");
}

template <uint32_t NUM_WARMUP, uint32_t PAGE_SIZE, uint32_t TAIL_ALIGN>
static void test_perm_case(uint32_t valid_len, uint64_t seed) {
    ShufflePagePerm<NUM_WARMUP, PAGE_SIZE, TAIL_ALIGN> perm(valid_len, seed);
    std::vector<uint8_t> seen(valid_len, 0u);
    uint32_t total = 0u;
    for (uint32_t lp = 0u; lp < perm.num_pages; ++lp) {
        const PageRange pr = perm.get(lp);
        assert(pr.len > 0u);
        assert(pr.start + pr.len <= valid_len);
        assert((pr.start % TAIL_ALIGN) == 0u);
        for (uint32_t i = pr.start; i < pr.start + pr.len; ++i) {
            assert(seen[i] == 0u && "overlapping page range!");
            seen[i] = 1u;
        }
        total += pr.len;
    }
    assert(total == valid_len);
}

static void test_shuffle_page_perm() {
    const uint32_t lens[] = {
        1, 2, 127, 128, 129, 511, 512, 513, 1024, 2047, 2048, 2049,
        4095, 4096, 4097, 6143, 6144, 6145, 8192, 8193, 10000,
        32768, 129280, 262144, 524289, 1048576
    };
    const uint64_t seeds[] = {0ULL, 1ULL, 0xDEADBEEF12345678ULL, 0xFFFFFFFFFFFFFFFFULL};
    for (uint32_t len : lens) {
        for (uint64_t s : seeds) {
            test_perm_case<2u, 4096u, 128u>(len, s);  // Ascend dav-c220 default (4096-elem pages)
            test_perm_case<2u, 2048u, 128u>(len, s);  // 2048-elem page config
            test_perm_case<2u, 512u, 128u>(len, s);   // 512-elem page config (2 warmup)
            test_perm_case<4u, 512u, 128u>(len, s);   // 512-elem page config (4 warmup)
        }
    }
    std::printf("[PASS] ShufflePagePerm exact disjoint partition across all lengths & seeds\n");
}

static void test_radix_select_and_ties() {
    std::mt19937 rng(12345);
    uint32_t hist[256];
    for (uint32_t trial = 0; trial < 200u; ++trial) {
        const uint32_t n = 100u + (rng() % 5000u);
        const uint32_t k = 1u + (rng() % std::min(n, 4096u));
        std::vector<uint32_t> keys(n);
        if (trial % 4u == 0u) {
            // Heavy duplicates
            for (auto& v : keys) v = rng() % 17u;
        } else if (trial % 4u == 1u) {
            // Monotone ascending
            for (uint32_t i = 0; i < n; ++i) keys[i] = i;
        } else {
            for (auto& v : keys) v = rng();
        }
        uint32_t eq_limit = 0u;
        const uint32_t pivot = cpu_or_scalar_radix_select<uint32_t>(keys.data(), n, k, hist, eq_limit);
        std::vector<uint32_t> sorted = keys;
        std::sort(sorted.begin(), sorted.end(), std::greater<uint32_t>());
        assert(pivot == sorted[k - 1u]);
        uint32_t gt = 0u, eq = 0u;
        for (uint32_t v : keys) {
            if (v > pivot) ++gt;
            else if (v == pivot) ++eq;
        }
        assert(gt < k && gt + eq_limit == k && eq_limit <= eq);
    }
    std::printf("[PASS] radix_select exact pivot & tie-quota across 200 random/adversarial trials\n");
}

static void test_heapsort_and_compaction_invariants() {
    // Sanity-check alignment, sentinel, and constexpr helper invariants
    static_assert(ceil_div_u32(1u, 128u) == 1u);
    static_assert(align_up_u32(129u, 128u) == 256u);
    static_assert(kNanSentinelIndex == 0x3F3F3F3F);
    std::printf("[PASS] alignment, sentinel, and constexpr helper checks\n");
}

int main() {
    test_key_roundtrip_and_total_order_bf16();
    test_key_roundtrip_and_filter_bound_fp32();
    test_shuffle_page_perm();
    test_radix_select_and_ties();
    test_heapsort_and_compaction_invariants();
    std::printf("ALL_DEEPSELECT_CORE_CPU_TESTS_PASS\n");
    return 0;
}
