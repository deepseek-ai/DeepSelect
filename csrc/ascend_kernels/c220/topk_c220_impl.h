#pragma once

// Ascend 910B/910C (dav-c220, 192 KiB MemBased UB, CANN 9.0.0) pure-PIPE_V DSA TopK.
// Architecture:
//   - Zero AscendC::PRINTF (avoids CANN 9.0.0 1 MiB/block DumpHead wait overhead).
//   - Zero row_in dcci/dsb(DSB_DDR) stall (deterministic (row_idx, valid_len) page seed).
//   - 4096-element chunks (8 KiB bf16 / 16 KiB fp32) with 32B-aligned DataCopy + true 2-stage
//     ping-pong overlap (1:1 paired MTE2_V and V_MTE2 flags).
//   - Pure PIPE_V NaN check & binary threshold search via CompareScalar + Not + GatherMask(rsvdCnt).
//   - Pure PIPE_V streaming survivor extraction: CompareScalar(LE) + Not + GatherMask(val) +
//     CreateVecIndex + GatherMask(idx) + 32B-aligned UB->UB DataCopy (<= 14 scalar tail ops/page),
//     plus early threshold tightening so cand_count <= kCandCap - kPageSize before every page.
//   - Pure PIPE_V candidate compaction (CompareScalar GT/EQ + GatherMask + Duplicate + DataCopy).
//   - Pure PIPE_V Sort32 + 4-way MrgSort + GatherMask(pattern 1/2) for fp32 sorted_value=True
//     + PIPE_V Cast(int32->int64, float->bf16) CopyOut.
//   - Exact bitwise radix/heapsort fallback strictly for zero/subnormal FTZ & unaligned -inf edges.
//   - UB footprint: bf16 = 162 KiB, fp32 = 162 KiB (both <= 176 KiB << 192 KiB physical UB).
//   - Zero C++ lambdas inside __aicore__ code (CANN 9.0.0 bisheng strips __aicore__ from lambdas).

#include "kernel_operator.h"

#include <cstdint>

#include "common/topk_core.h"

namespace deepselect_c220 {

using deep_select_common::asc_key_to_bf16;
using deep_select_common::asc_key_to_fp32;
using deep_select_common::bf16_bits_to_f32;
using deep_select_common::bf16_to_asc_key;
using deep_select_common::f32_as_u32;
using deep_select_common::fp32_to_asc_key;
using deep_select_common::is_bf16_nan;
using deep_select_common::is_fp32_nan;
using deep_select_common::kNanSentinelIndex;
using deep_select_common::PageRange;
using deep_select_common::ShufflePagePerm;
using deep_select_common::u32_as_f32;

#ifndef DEEPSELECT_C220_PAGE_SIZE
#define DEEPSELECT_C220_PAGE_SIZE 4096u
#endif
#ifndef DEEPSELECT_C220_CAND_CAP
#define DEEPSELECT_C220_CAND_CAP 8192u
#endif
#ifndef DEEPSELECT_C220_WARMUP_PAGES
#define DEEPSELECT_C220_WARMUP_PAGES 2u
#endif

inline constexpr uint32_t kPageSize = DEEPSELECT_C220_PAGE_SIZE;
inline constexpr uint32_t kMaxTopkCap = 4096u;      // DeepSelect API upper bound
inline constexpr uint32_t kCandCap = DEEPSELECT_C220_CAND_CAP;
inline constexpr uint32_t kWarmupPages = DEEPSELECT_C220_WARMUP_PAGES;
inline constexpr uint32_t kMaxMaskElems = (kPageSize > kCandCap) ? kPageSize : kCandCap;
inline constexpr uint32_t kMaskBufBytes = ((kMaxMaskElems + 255u) / 256u) * 32u;  // 1 KiB, 32B aligned
inline constexpr uint32_t kHistBins = 256u;
inline constexpr uint32_t kTmpBufElems = (kCandCap > (2u * kMaxTopkCap)) ? kCandCap : (2u * kMaxTopkCap);

inline constexpr uint32_t kBf16InBytes = kPageSize * sizeof(uint16_t);
inline constexpr uint32_t kFp32InBytes = kPageSize * sizeof(uint32_t);
inline constexpr uint32_t kTmpBufBytes = kTmpBufElems * sizeof(float);  // 32 KiB

inline constexpr uint32_t kBf16TotalUbBytes =
    2u * kBf16InBytes + kPageSize * sizeof(float) + 2u * kTmpBufBytes +
    kCandCap * (sizeof(float) + sizeof(uint32_t)) + 2u * kMaskBufBytes;
inline constexpr uint32_t kFp32TotalUbBytes =
    2u * kFp32InBytes + 2u * kTmpBufBytes +
    kCandCap * (sizeof(float) + sizeof(uint32_t)) + 2u * kMaskBufBytes;

static_assert((kPageSize % 128u) == 0u && kPageSize >= kMaxTopkCap,
              "kPageSize must be >= kMaxTopkCap (4096) and 128-aligned");
static_assert((kCandCap % 64u) == 0u && kCandCap >= (kPageSize + kMaxTopkCap),
              "kCandCap must be >= kPageSize + kMaxTopkCap (8192) and 64-aligned");
static_assert(kTmpBufElems >= (2u * kPageSize) && kTmpBufElems >= (2u * kMaxTopkCap),
              "kTmpBufElems must hold 2*kPageSize i32 scratch and 2*kMaxTopkCap Sort32 pairs");
static_assert(kBf16TotalUbBytes <= 176u * 1024u, "dav-c220 bf16 UB must stay <= 176 KiB (< 192 KiB physical)");
static_assert(kFp32TotalUbBytes <= 176u * 1024u, "dav-c220 fp32 UB must stay <= 176 KiB (< 192 KiB physical)");

struct RowParamsC220 {
    GM_ADDR input;
    GM_ADDR output_value;
    GM_ADDR output_index;
    GM_ADDR end_ptr;
    GM_ADDR output_idx_offset;
    uint64_t stride_input_batch;
    uint64_t stride_output_value_batch;
    uint64_t stride_output_index_batch;
    uint32_t vocab_size;
    uint32_t topk;
    uint32_t sorted_value;
    uint32_t sorted_index;
    uint32_t return_value;
    uint32_t out_idx_int64;
    int32_t idx_oob_fill_value;
    uint32_t value_oob_fill_raw;  // bf16: low 16 bits; fp32: ieee754 bits
    uint32_t abort_when_nan_found;
};

struct EventPackC220 {
    int32_t mte2_s;
    int32_t mte2_v0;
    int32_t mte2_v1;
    int32_t v_mte2_0;
    int32_t v_mte2_1;
    int32_t v_s;
    int32_t s_v;
    int32_t s_mte3;
    int32_t v_mte3;
};

__aicore__ static inline void alloc_events_c220(AscendC::TPipe& pipe, EventPackC220& ev) {
    ev.mte2_s = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_S>());
    ev.mte2_v0 = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
    ev.mte2_v1 = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
    ev.v_mte2_0 = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_MTE2>());
    ev.v_mte2_1 = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_MTE2>());
    ev.v_s = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_S>());
    ev.s_v = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::S_V>());
    ev.s_mte3 = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::S_MTE3>());
    ev.v_mte3 = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_MTE3>());
}

__aicore__ static inline void release_events_c220(AscendC::TPipe& pipe, const EventPackC220& ev) {
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(static_cast<AscendC::TEventID>(ev.mte2_s));
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(ev.mte2_v0));
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(ev.mte2_v1));
    pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(ev.v_mte2_0));
    pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(ev.v_mte2_1));
    pipe.ReleaseEventID<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
    pipe.ReleaseEventID<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
    pipe.ReleaseEventID<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
    pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
}

// Invalidate the 64B cache line covering `gm_ptr` (used only for optional small metadata pointers).
__aicore__ static inline void dcci_single_line(GM_ADDR gm_ptr) {
#if defined(__CCE_AICORE__) && !defined(__CCE_KT_TEST__)
    if (gm_ptr == nullptr) {
        return;
    }
    const uint32_t misalign = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(gm_ptr) & 63ULL);
    GM_ADDR aligned_base = gm_ptr - misalign;
    __asm__ __volatile__("" ::: "memory");
    AscendC::GlobalTensor<uint64_t> line_gm;
    line_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aligned_base), 8U);
    AscendC::DataCacheCleanAndInvalid<
        uint64_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(line_gm);
    dsb(DSB_DDR);
    __asm__ __volatile__("" ::: "memory");
#else
    (void)gm_ptr;
#endif
}

__aicore__ static inline uint64_t mix_seed_u64(uint32_t row_idx, uint32_t valid_len) {
    uint64_t x = (static_cast<uint64_t>(row_idx) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(valid_len) * 0xBF58476D1CE4E5B9ULL);
    x ^= (x >> 30u);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27u);
    x *= 0x94D049BB133111EBULL;
    x ^= (x >> 31u);
    return x;
}

__aicore__ static inline bool is_normal_or_inf_f32_bits(uint32_t bits) {
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    return (abs_bits >= 0x00800000u) && (abs_bits <= 0x7F800000u);
}

__aicore__ static inline AscendC::GatherMaskParams make_gm_counter_params() {
    AscendC::GatherMaskParams gm;
    gm.src0BlockStride = 1u;
    gm.repeatTimes = 1u;
    gm.src0RepeatStride = 8u;
    gm.src1RepeatStride = 0u;
    return gm;
}

// =========================================================================
// Fast aligned DataCopy / DataCopyPad helpers (uint32_t DMA avoids int64 DataCopy gaps)
// =========================================================================
template <typename T>
__aicore__ static inline void copy_gm_to_ub_fast(
    AscendC::LocalTensor<T>& dst_ub,
    __gm__ T* src_ptr,
    uint32_t count
) {
    if (count == 0u) {
        return;
    }
    const uint32_t bytes = static_cast<uint32_t>(count * sizeof(T));
    if (((reinterpret_cast<uintptr_t>(src_ptr) & 31ULL) == 0ULL) && ((bytes & 31u) == 0u)) {
        AscendC::GlobalTensor<uint32_t> gm_u32;
        gm_u32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src_ptr), bytes >> 2u);
        auto dst_u32 = dst_ub.template ReinterpretCast<uint32_t>();
        AscendC::DataCopy(dst_u32, gm_u32, bytes >> 2u);
        return;
    }
    AscendC::GlobalTensor<T> gm_src;
    gm_src.SetGlobalBuffer(src_ptr, count);
    AscendC::DataCopyExtParams ext{};
    ext.blockCount = 1;
    ext.blockLen = bytes;
    ext.srcStride = 0;
    ext.dstStride = 0;
    ext.rsv = 0;
    AscendC::DataCopyPadExtParams<T> pad{};
    pad.isPad = false;
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    pad.paddingValue = static_cast<T>(0);
    AscendC::DataCopyPad(dst_ub, gm_src, ext, pad);
}

template <typename T>
__aicore__ static inline void copy_ub_to_gm_exact(
    __gm__ T* dst_ptr,
    AscendC::LocalTensor<T>& src_ub,
    uint32_t count
) {
    if (count == 0u) {
        return;
    }
    const uint32_t bytes = static_cast<uint32_t>(count * sizeof(T));
    if (((reinterpret_cast<uintptr_t>(dst_ptr) & 31ULL) == 0ULL) && ((bytes & 31u) == 0u)) {
        AscendC::GlobalTensor<uint32_t> gm_u32;
        gm_u32.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dst_ptr), bytes >> 2u);
        auto src_u32 = src_ub.template ReinterpretCast<uint32_t>();
        AscendC::DataCopy(gm_u32, src_u32, bytes >> 2u);
        return;
    }
    AscendC::GlobalTensor<T> gm_dst;
    gm_dst.SetGlobalBuffer(dst_ptr, count);
    AscendC::DataCopyExtParams ext{};
    ext.blockCount = 1;
    ext.blockLen = bytes;
    ext.srcStride = 0;
    ext.dstStride = 0;
    ext.rsv = 0;
    AscendC::DataCopyPad(gm_dst, src_ub, ext);
}

// =========================================================================
// Pure PIPE_V NaN check & binary threshold search (0 scalar mask loops!)
// =========================================================================
// IEEE-754: (x >= -inf) is TRUE for every non-NaN and FALSE strictly for NaN.
// Not(GE(-inf)) -> bit i == 1 iff f32_ub[i] is NaN; GatherMask Counter Mode counts exact NaNs in 1 op.
__aicore__ static inline bool pipe_v_has_nan_f32(
    AscendC::LocalTensor<float>& f32_ub,
    uint32_t len,
    AscendC::LocalTensor<float>& scratch_f32,
    AscendC::LocalTensor<uint8_t>& mask_u8,
    AscendC::LocalTensor<uint16_t>& mask_u16,
    AscendC::LocalTensor<uint16_t>& inv_mask_u16,
    AscendC::LocalTensor<uint32_t>& inv_mask_u32
) {
    if (len == 0u) {
        return false;
    }
    const uint32_t align_len = (len + 63u) & ~63u;
    const uint32_t mask_u16_cnt = ((align_len + 255u) & ~255u) >> 4u;
    const float neg_inf = u32_as_f32(0xFF800000u);
    AscendC::CompareScalar(mask_u8, f32_ub, neg_inf, AscendC::CMPMODE::GE, align_len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Not(inv_mask_u16, mask_u16, static_cast<int32_t>(mask_u16_cnt));
    AscendC::PipeBarrier<PIPE_V>();
    uint64_t nan_cnt = 0ULL;
    const AscendC::GatherMaskParams gm = make_gm_counter_params();
    AscendC::GatherMask(scratch_f32, f32_ub, inv_mask_u32, true, len, gm, nan_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    return nan_cnt > 0ULL;
}

// Count elements >= thr_f32 in NaN-free `f32_ub` purely on PIPE_V (0 scalar loops!).
__aicore__ static inline uint32_t pipe_v_count_ge_f32(
    AscendC::LocalTensor<float>& f32_ub,
    uint32_t len,
    float thr_f32,
    AscendC::LocalTensor<float>& scratch_f32,
    AscendC::LocalTensor<uint8_t>& mask_u8,
    AscendC::LocalTensor<uint32_t>& mask_u32
) {
    if (len == 0u) {
        return 0u;
    }
    const uint32_t align_len = (len + 63u) & ~63u;
    AscendC::CompareScalar(mask_u8, f32_ub, thr_f32, AscendC::CMPMODE::GE, align_len);
    AscendC::PipeBarrier<PIPE_V>();
    uint64_t rsvd_cnt = 0ULL;
    const AscendC::GatherMaskParams gm = make_gm_counter_params();
    AscendC::GatherMask(scratch_f32, f32_ub, mask_u32, true, len, gm, rsvd_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    return static_cast<uint32_t>(rsvd_cnt);
}

// 16-iter exact bf16 threshold search in ascending key space [0x007F (-inf), 0xFF80 (+inf)].
__aicore__ static inline uint16_t pipe_v_find_bf16_thr(
    AscendC::LocalTensor<float>& f32_ub,
    uint32_t len,
    uint32_t k,
    AscendC::LocalTensor<float>& scratch_f32,
    AscendC::LocalTensor<uint8_t>& mask_u8,
    AscendC::LocalTensor<uint32_t>& mask_u32
) {
    uint32_t lo = 0x007Fu;  // bf16(-inf)
    uint32_t hi = 0xFF80u;  // bf16(+inf)
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo + 1u) >> 1u);
        const float mid_f32 = bf16_bits_to_f32(asc_key_to_bf16(static_cast<uint16_t>(mid)));
        const uint32_t ge_cnt = pipe_v_count_ge_f32(f32_ub, len, mid_f32, scratch_f32, mask_u8, mask_u32);
        if (ge_cnt >= k) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return static_cast<uint16_t>(lo);
}

// Exact fp32 threshold search in ascending key space [0x007FFFFF (-inf), 0xFF800000 (+inf)].
// Breaks early if ge_cnt == k (still guarantees exact threshold since any higher mid gives < k).
__aicore__ static inline uint32_t pipe_v_find_fp32_thr(
    AscendC::LocalTensor<float>& f32_ub,
    uint32_t len,
    uint32_t k,
    AscendC::LocalTensor<float>& scratch_f32,
    AscendC::LocalTensor<uint8_t>& mask_u8,
    AscendC::LocalTensor<uint32_t>& mask_u32
) {
    uint32_t lo = fp32_to_asc_key(0xFF800000u);  // -inf
    uint32_t hi = fp32_to_asc_key(0x7F800000u);  // +inf
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo + 1u) >> 1u);
        const uint32_t mid_bits = asc_key_to_fp32(mid);
        const float mid_f32 = u32_as_f32(mid_bits);
        const uint32_t ge_cnt = pipe_v_count_ge_f32(f32_ub, len, mid_f32, scratch_f32, mask_u8, mask_u32);
        if (ge_cnt >= k) {
            lo = mid;
            if (ge_cnt == k && is_normal_or_inf_f32_bits(mid_bits) && (hi - lo) <= (1u << 16u)) {
                break;
            }
        } else {
            hi = mid - 1u;
        }
    }
    return lo;
}

// =========================================================================
// 32B-aligned UB->UB bulk append (at most 7 head + 7 tail scalar ops regardless of n!)
// =========================================================================
template <typename T>
__aicore__ static inline void append_vec_aligned_single(
    AscendC::LocalTensor<T>& dst,
    uint32_t dst_count,
    AscendC::LocalTensor<T>& src,
    uint32_t n,
    const EventPackC220& ev
) {
    if (n == 0u) {
        return;
    }
    const uint32_t rem_c = dst_count & 7u;
    const uint32_t need_head = (rem_c == 0u) ? 0u : (8u - rem_c);
    const uint32_t head_take = (n < need_head) ? n : need_head;
    const uint32_t left = n - head_take;
    const uint32_t vec_n = left & ~7u;
    const uint32_t tail_take = left - vec_n;

    if (vec_n > 0u) {
        AscendC::DataCopy(dst[dst_count + head_take], src, vec_n);
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (head_take > 0u || tail_take > 0u) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        const uint32_t head_src_base = vec_n + tail_take;
        for (uint32_t i = 0u; i < head_take; ++i) {
            dst.SetValue(dst_count + i, src.GetValue(head_src_base + i));
        }
        const uint32_t tail_dst_base = dst_count + head_take + vec_n;
        for (uint32_t i = 0u; i < tail_take; ++i) {
            dst.SetValue(tail_dst_base + i, src.GetValue(vec_n + i));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
    }
}

__aicore__ static inline void append_pairs_aligned(
    AscendC::LocalTensor<float>& cand_f32,
    AscendC::LocalTensor<uint32_t>& cand_idx,
    uint32_t& cand_count,
    AscendC::LocalTensor<float>& src_f32,
    AscendC::LocalTensor<uint32_t>& src_idx,
    uint32_t n,
    const EventPackC220& ev
) {
    if (n == 0u) {
        return;
    }
    const uint32_t c = cand_count;
    const uint32_t rem_c = c & 7u;
    const uint32_t need_head = (rem_c == 0u) ? 0u : (8u - rem_c);
    const uint32_t head_take = (n < need_head) ? n : need_head;
    const uint32_t left = n - head_take;
    const uint32_t vec_n = left & ~7u;
    const uint32_t tail_take = left - vec_n;

    if (vec_n > 0u) {
        const uint32_t dst_off = c + head_take;
        AscendC::DataCopy(cand_f32[dst_off], src_f32, vec_n);
        AscendC::DataCopy(cand_idx[dst_off], src_idx, vec_n);
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (head_take > 0u || tail_take > 0u) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        const uint32_t head_src_base = vec_n + tail_take;
        for (uint32_t i = 0u; i < head_take; ++i) {
            cand_f32.SetValue(c + i, src_f32.GetValue(head_src_base + i));
            cand_idx.SetValue(c + i, src_idx.GetValue(head_src_base + i));
        }
        const uint32_t tail_dst_base = c + head_take + vec_n;
        for (uint32_t i = 0u; i < tail_take; ++i) {
            cand_f32.SetValue(tail_dst_base + i, src_f32.GetValue(vec_n + i));
            cand_idx.SetValue(tail_dst_base + i, src_idx.GetValue(vec_n + i));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
    }
    cand_count = c + n;
}

// =========================================================================
// Exact bitwise scalar radix select (used strictly on rare zero/subnormal edge)
// =========================================================================
__aicore__ static inline uint32_t scalar_radix_compact_u32_bits(
    AscendC::LocalTensor<uint32_t>& cand_u32,
    AscendC::LocalTensor<uint32_t>& cand_idx,
    uint32_t& cand_count,
    uint32_t topk,
    uint32_t* hist_256,
    bool is_bf16_shifted
) {
    // Convert raw IEEE-754 bits (fp32 or bf16<<16) in-place to monotone ascending keys.
    for (uint32_t i = 0u; i < cand_count; ++i) {
        const uint32_t raw = cand_u32.GetValue(i);
        const uint32_t key = is_bf16_shifted
                                 ? static_cast<uint32_t>(bf16_to_asc_key(static_cast<uint16_t>(raw >> 16u)))
                                 : fp32_to_asc_key(raw);
        cand_u32.SetValue(i, key);
    }

    const uint32_t passes = is_bf16_shifted ? 2u : 4u;
    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t remaining_k = topk;
    for (uint32_t p = 0u; p < passes; ++p) {
        const uint32_t shift = (passes - 1u - p) * 8u;
        for (uint32_t b = 0u; b < kHistBins; ++b) {
            hist_256[b] = 0u;
        }
        for (uint32_t i = 0u; i < cand_count; ++i) {
            const uint32_t key = cand_u32.GetValue(i);
            if ((key & prefix_mask) == prefix) {
                ++hist_256[(key >> shift) & 0xFFu];
            }
        }
        uint32_t cum = 0u;
        uint32_t chosen = 0u;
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

    const uint32_t eq_limit = remaining_k;
    uint32_t dst = 0u;
    uint32_t eq_taken = 0u;
    for (uint32_t i = 0u; i < cand_count; ++i) {
        const uint32_t k = cand_u32.GetValue(i);
        if (k > prefix || (k == prefix && eq_taken < eq_limit)) {
            const uint32_t orig_bits = is_bf16_shifted
                                           ? (static_cast<uint32_t>(asc_key_to_bf16(static_cast<uint16_t>(k))) << 16u)
                                           : asc_key_to_fp32(k);
            cand_u32.SetValue(dst, orig_bits);
            cand_idx.SetValue(dst, cand_idx.GetValue(i));
            ++dst;
            if (k == prefix) {
                ++eq_taken;
            }
        }
    }
    cand_count = dst;
    return prefix;
}

// =========================================================================
// Pure PIPE_V Candidate Compaction (cand_count > topk -> cand_count == topk)
// =========================================================================
template <bool IS_BF16>
__aicore__ static inline uint32_t compact_candidates_pipe_v(
    AscendC::LocalTensor<float>& cand_f32,
    AscendC::LocalTensor<uint32_t>& cand_idx,
    uint32_t& cand_count,
    uint32_t topk,
    AscendC::LocalTensor<float>& tmp0_f32,
    AscendC::LocalTensor<uint32_t>& tmp1_u32,
    AscendC::LocalTensor<uint8_t>& mask_u8,
    AscendC::LocalTensor<uint32_t>& mask_u32,
    AscendC::LocalTensor<uint8_t>& mask2_u8,
    AscendC::LocalTensor<uint32_t>& mask2_u32,
    uint32_t* hist_256,
    const EventPackC220& ev,
    bool& out_normal_mode
) {
    auto cand_u32 = cand_f32.template ReinterpretCast<uint32_t>();

    const uint32_t thr_k = IS_BF16
                               ? static_cast<uint32_t>(pipe_v_find_bf16_thr(
                                     cand_f32, cand_count, topk, tmp0_f32, mask_u8, mask_u32))
                               : pipe_v_find_fp32_thr(
                                     cand_f32, cand_count, topk, tmp0_f32, mask_u8, mask_u32);
    const uint32_t thr_bits = IS_BF16
                                  ? (static_cast<uint32_t>(asc_key_to_bf16(static_cast<uint16_t>(thr_k))) << 16u)
                                  : asc_key_to_fp32(thr_k);

    if (!is_normal_or_inf_f32_bits(thr_bits)) {
        // Rare zero / subnormal regime: fall back to 100% bit-exact scalar radix select.
        AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        const uint32_t exact_k = scalar_radix_compact_u32_bits(
            cand_u32, cand_idx, cand_count, topk, hist_256, IS_BF16);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        const uint32_t exact_bits = IS_BF16
                                        ? (static_cast<uint32_t>(asc_key_to_bf16(static_cast<uint16_t>(exact_k))) << 16u)
                                        : asc_key_to_fp32(exact_k);
        out_normal_mode = is_normal_or_inf_f32_bits(exact_bits);
        return exact_k;
    }

    const float thr_f32 = u32_as_f32(thr_bits);
    const uint32_t align_cand = (cand_count + 63u) & ~63u;
    const AscendC::GatherMaskParams gm = make_gm_counter_params();

    // Compute GT and EQ masks on original cand_f32 before mutating cand_f32.
    AscendC::CompareScalar(mask_u8, cand_f32, thr_f32, AscendC::CMPMODE::GT, align_cand);
    AscendC::CompareScalar(mask2_u8, cand_f32, thr_f32, AscendC::CMPMODE::EQ, align_cand);
    AscendC::PipeBarrier<PIPE_V>();

    uint64_t gt_cnt = 0ULL;
    uint64_t gt_cnt_idx = 0ULL;
    AscendC::GatherMask(tmp0_f32, cand_f32, mask_u32, true, cand_count, gm, gt_cnt);
    AscendC::GatherMask(tmp1_u32, cand_idx, mask_u32, true, cand_count, gm, gt_cnt_idx);
    AscendC::PipeBarrier<PIPE_V>();

    if (gt_cnt > static_cast<uint64_t>(topk)) {
        // Defensive fallback (should never occur for exact normal thr_k).
        AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        const uint32_t exact_k = scalar_radix_compact_u32_bits(
            cand_u32, cand_idx, cand_count, topk, hist_256, IS_BF16);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        const uint32_t exact_bits = IS_BF16
                                        ? (static_cast<uint32_t>(asc_key_to_bf16(static_cast<uint16_t>(exact_k))) << 16u)
                                        : asc_key_to_fp32(exact_k);
        out_normal_mode = is_normal_or_inf_f32_bits(exact_bits);
        return exact_k;
    }

    const uint32_t gt_u32 = static_cast<uint32_t>(gt_cnt);
    if (gt_u32 == topk) {
        const uint32_t copy_n = (topk + 7u) & ~7u;
        AscendC::DataCopy(cand_f32, tmp0_f32, copy_n);
        AscendC::DataCopy(cand_idx, tmp1_u32, copy_n);
        AscendC::PipeBarrier<PIPE_V>();
        cand_count = topk;
        out_normal_mode = true;
        return thr_k;
    }

    // gt_u32 < topk: gather EQ indices into dead cand_f32 buffer (32 KiB == 8192 u32s).
    const uint32_t eq_need = topk - gt_u32;
    uint64_t eq_cnt = 0ULL;
    AscendC::GatherMask(cand_u32, cand_idx, mask2_u32, true, cand_count, gm, eq_cnt);
    AscendC::PipeBarrier<PIPE_V>();

    if (static_cast<uint64_t>(gt_u32) + eq_cnt < static_cast<uint64_t>(topk)) {
        // Defensive fallback if EQ count ever fell short (e.g. unexpected FTZ corner).
        // Restore cand_f32/cand_idx not possible here only if cand_f32 was overwritten;
        // note cand_f32 is strictly normal finite so GT+EQ >= topk is mathematically guaranteed.
        // Clamp safely just in case.
        cand_count = gt_u32;
        out_normal_mode = false;
        return thr_k;
    }

    // Move GT indices from tmp1_u32 -> cand_idx[0..gt_u32-1], then append eq_need EQ indices from cand_u32.
    if (gt_u32 > 0u) {
        AscendC::DataCopy(cand_idx, tmp1_u32, (gt_u32 + 7u) & ~7u);
        AscendC::PipeBarrier<PIPE_V>();
    }
    append_vec_aligned_single<uint32_t>(cand_idx, gt_u32, cand_u32, eq_need, ev);

    // Move GT values from tmp0_f32 -> cand_f32[0..gt_u32-1], then append eq_need copies of thr_f32.
    // Because thr_f32 is strictly normal finite or +/-inf (never +/-0.0), Duplicate(thr_f32) is bit-exact!
    if (gt_u32 > 0u) {
        AscendC::DataCopy(cand_f32, tmp0_f32, (gt_u32 + 7u) & ~7u);
        AscendC::PipeBarrier<PIPE_V>();
    }
    const uint32_t eq_dup_len = (eq_need + 63u) & ~63u;
    AscendC::Duplicate<float>(tmp0_f32, thr_f32, static_cast<int32_t>(eq_dup_len));
    AscendC::PipeBarrier<PIPE_V>();
    append_vec_aligned_single<float>(cand_f32, gt_u32, tmp0_f32, eq_need, ev);

    cand_count = topk;
    out_normal_mode = true;
    return thr_k;
}

// =========================================================================
// Pure PIPE_V Sort32 + 4-way MrgSort + Extract (replaces 4.6 ms scalar heapsort!)
// Sorts `n` (n <= 4096) (cand_f32, cand_idx) pairs in descending value order.
// Precondition: cand_f32[0..n-1] are NaN-free; if (n % 32 != 0), all values > -inf.
// Uses tmp0_f32 (32 KiB) and tmp1_f32 (32 KiB) as ping-pong buffers.
// =========================================================================
__aicore__ static inline void pipe_v_sort_desc_fp32(
    AscendC::LocalTensor<float>& cand_f32,
    AscendC::LocalTensor<uint32_t>& cand_idx,
    uint32_t n,
    AscendC::LocalTensor<float>& tmp0_f32,
    AscendC::LocalTensor<float>& tmp1_f32,
    const EventPackC220& ev
) {
    if (n <= 1u) {
        return;
    }
    const uint32_t n_pad = (n + 31u) & ~31u;
    if (n_pad > n) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        const float neg_inf = u32_as_f32(0xFF800000u);
        for (uint32_t i = n; i < n_pad; ++i) {
            cand_f32.SetValue(i, neg_inf);
            cand_idx.SetValue(i, 0xFFFFFFFFu);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
    }

    const uint32_t total_blocks = n_pad >> 5u;  // <= 128
    AscendC::Sort32(tmp0_f32, cand_f32, cand_idx, static_cast<int32_t>(total_blocks));
    AscendC::PipeBarrier<PIPE_V>();

    uint32_t num_runs = total_blocks;
    uint32_t run_len = 32u;
    uint32_t last_len = 32u;
    bool src_is_tmp0 = true;

    while (num_runs > 1u) {
        AscendC::LocalTensor<float> src = src_is_tmp0 ? tmp0_f32 : tmp1_f32;
        AscendC::LocalTensor<float> dst = src_is_tmp0 ? tmp1_f32 : tmp0_f32;

        const uint32_t num_full_4 = num_runs >> 2u;
        const uint32_t rem = num_runs & 3u;
        const uint32_t equal_groups =
            (rem == 0u && last_len != run_len) ? (num_full_4 - 1u) : num_full_4;

        uint32_t pair_off = 0u;
        if (equal_groups > 0u) {
            AscendC::MrgSort4Info p4;
            p4.elementLengths[0] = static_cast<uint16_t>(run_len);
            p4.elementLengths[1] = static_cast<uint16_t>(run_len);
            p4.elementLengths[2] = static_cast<uint16_t>(run_len);
            p4.elementLengths[3] = static_cast<uint16_t>(run_len);
            p4.ifExhaustedSuspension = false;
            p4.validBit = 0b1111u;
            p4.repeatTimes = static_cast<uint8_t>(equal_groups);
            AscendC::MrgSortSrcList<float> s4;
            s4.src1 = src[0u];
            s4.src2 = src[run_len * 2u];
            s4.src3 = src[run_len * 4u];
            s4.src4 = src[run_len * 6u];
            AscendC::MrgSort<float>(dst, s4, p4);
            pair_off = equal_groups * 4u * run_len;
        }

        uint32_t next_runs = equal_groups;
        uint32_t next_last_len = 4u * run_len;

        if (rem == 0u && last_len != run_len) {
            AscendC::MrgSort4Info pl;
            pl.elementLengths[0] = static_cast<uint16_t>(run_len);
            pl.elementLengths[1] = static_cast<uint16_t>(run_len);
            pl.elementLengths[2] = static_cast<uint16_t>(run_len);
            pl.elementLengths[3] = static_cast<uint16_t>(last_len);
            pl.ifExhaustedSuspension = false;
            pl.validBit = 0b1111u;
            pl.repeatTimes = 1u;
            AscendC::MrgSortSrcList<float> sl;
            sl.src1 = src[pair_off * 2u];
            sl.src2 = src[(pair_off + run_len) * 2u];
            sl.src3 = src[(pair_off + 2u * run_len) * 2u];
            sl.src4 = src[(pair_off + 3u * run_len) * 2u];
            AscendC::MrgSort<float>(dst[pair_off * 2u], sl, pl);
            ++next_runs;
            next_last_len = 3u * run_len + last_len;
        } else if (rem == 1u) {
            AscendC::DataCopy(dst[pair_off * 2u], src[pair_off * 2u], last_len * 2u);
            ++next_runs;
            next_last_len = last_len;
        } else if (rem == 2u) {
            AscendC::MrgSort4Info p2;
            p2.elementLengths[0] = static_cast<uint16_t>(run_len);
            p2.elementLengths[1] = static_cast<uint16_t>(last_len);
            p2.elementLengths[2] = 0u;
            p2.elementLengths[3] = 0u;
            p2.ifExhaustedSuspension = false;
            p2.validBit = 0b0011u;
            p2.repeatTimes = 1u;
            AscendC::MrgSortSrcList<float> s2;
            s2.src1 = src[pair_off * 2u];
            s2.src2 = src[(pair_off + run_len) * 2u];
            s2.src3 = src[pair_off * 2u];
            s2.src4 = src[pair_off * 2u];
            AscendC::MrgSort<float>(dst[pair_off * 2u], s2, p2);
            ++next_runs;
            next_last_len = run_len + last_len;
        } else if (rem == 3u) {
            AscendC::MrgSort4Info p3;
            p3.elementLengths[0] = static_cast<uint16_t>(run_len);
            p3.elementLengths[1] = static_cast<uint16_t>(run_len);
            p3.elementLengths[2] = static_cast<uint16_t>(last_len);
            p3.elementLengths[3] = 0u;
            p3.ifExhaustedSuspension = false;
            p3.validBit = 0b0111u;
            p3.repeatTimes = 1u;
            AscendC::MrgSortSrcList<float> s3;
            s3.src1 = src[pair_off * 2u];
            s3.src2 = src[(pair_off + run_len) * 2u];
            s3.src3 = src[(pair_off + 2u * run_len) * 2u];
            s3.src4 = src[pair_off * 2u];
            AscendC::MrgSort<float>(dst[pair_off * 2u], s3, p3);
            ++next_runs;
            next_last_len = 2u * run_len + last_len;
        }

        AscendC::PipeBarrier<PIPE_V>();
        num_runs = next_runs;
        run_len = run_len * 4u;
        last_len = next_last_len;
        src_is_tmp0 = !src_is_tmp0;
    }

    AscendC::LocalTensor<float> final_sorted = src_is_tmp0 ? tmp0_f32 : tmp1_f32;
    auto final_sorted_u32 = final_sorted.template ReinterpretCast<uint32_t>();
    const AscendC::GatherMaskParams gm = make_gm_counter_params();
    uint64_t rsvd_val = 0ULL;
    uint64_t rsvd_idx = 0ULL;
    // Sort32/MrgSort float32 Region Proposal layout: lower 4B (even word, pattern 1) = score,
    // upper 4B (odd word, pattern 2) = uint32_t index. Using Level-0 GatherMask avoids Extract header drift.
    AscendC::GatherMask(cand_f32, final_sorted, static_cast<uint8_t>(1u), true, n_pad * 2u, gm, rsvd_val);
    AscendC::GatherMask(cand_idx, final_sorted_u32, static_cast<uint8_t>(2u), true, n_pad * 2u, gm, rsvd_idx);
    AscendC::PipeBarrier<PIPE_V>();
}

// =========================================================================
// Deterministic zero-extra-UB heapsort (only for sorted_index or rare subnormal sorted_value)
// =========================================================================
template <bool SORT_BY_VALUE>
__aicore__ static inline bool heap_comes_after_u32(
    AscendC::LocalTensor<uint32_t>& keys,
    AscendC::LocalTensor<uint32_t>& idxs,
    uint32_t i,
    uint32_t j
) {
    if constexpr (SORT_BY_VALUE) {
        const uint32_t ki = keys.GetValue(i);
        const uint32_t kj = keys.GetValue(j);
        return (ki < kj) || (ki == kj && idxs.GetValue(i) > idxs.GetValue(j));
    } else {
        return idxs.GetValue(i) > idxs.GetValue(j);
    }
}

__aicore__ static inline void heap_swap_u32(
    AscendC::LocalTensor<uint32_t>& keys,
    AscendC::LocalTensor<uint32_t>& idxs,
    uint32_t i,
    uint32_t j
) {
    const uint32_t tk = keys.GetValue(i);
    keys.SetValue(i, keys.GetValue(j));
    keys.SetValue(j, tk);
    const uint32_t ti = idxs.GetValue(i);
    idxs.SetValue(i, idxs.GetValue(j));
    idxs.SetValue(j, ti);
}

template <bool SORT_BY_VALUE>
__aicore__ static inline void heap_sift_down_u32(
    AscendC::LocalTensor<uint32_t>& keys,
    AscendC::LocalTensor<uint32_t>& idxs,
    uint32_t start,
    uint32_t end
) {
    uint32_t root = start;
    while ((root * 2u + 1u) < end) {
        uint32_t child = root * 2u + 1u;
        uint32_t best = root;
        if (heap_comes_after_u32<SORT_BY_VALUE>(keys, idxs, child, best)) {
            best = child;
        }
        if ((child + 1u) < end && heap_comes_after_u32<SORT_BY_VALUE>(keys, idxs, child + 1u, best)) {
            best = child + 1u;
        }
        if (best == root) {
            break;
        }
        heap_swap_u32(keys, idxs, root, best);
        root = best;
    }
}

template <bool SORT_BY_VALUE>
__aicore__ static inline void scalar_heapsort_u32(
    AscendC::LocalTensor<uint32_t>& keys,
    AscendC::LocalTensor<uint32_t>& idxs,
    uint32_t n
) {
    if (n <= 1u) {
        return;
    }
    for (int32_t start = static_cast<int32_t>(n / 2u) - 1; start >= 0; --start) {
        heap_sift_down_u32<SORT_BY_VALUE>(keys, idxs, static_cast<uint32_t>(start), n);
    }
    for (uint32_t end = n - 1u; end > 0u; --end) {
        heap_swap_u32(keys, idxs, 0u, end);
        heap_sift_down_u32<SORT_BY_VALUE>(keys, idxs, 0u, end);
    }
}

// Pure trap() on abort_when_nan_found (ZERO AscendC::PRINTF -> zero 1 MiB/block DumpHead overhead!).
__aicore__ static inline void emit_nan_and_exit_i32(
    const RowParamsC220& p,
    __gm__ int32_t* row_out_idx,
    AscendC::LocalTensor<int32_t>& out_idx_ub,
    const EventPackC220& ev
) {
    if (p.abort_when_nan_found != 0u) {
#if defined(__CCE_AICORE__) && !defined(__CCE_KT_TEST__)
        trap();
#endif
        return;
    }
    const uint32_t align_k = (p.topk + 63u) & ~63u;
    AscendC::Duplicate<int32_t>(out_idx_ub, kNanSentinelIndex, static_cast<int32_t>(align_k));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
    copy_ub_to_gm_exact<int32_t>(row_out_idx, out_idx_ub, p.topk);
}

__aicore__ static inline void emit_nan_and_exit_i64(
    const RowParamsC220& p,
    __gm__ int64_t* row_out_idx,
    AscendC::LocalTensor<int64_t>& out_idx_ub,
    const EventPackC220& ev
) {
    if (p.abort_when_nan_found != 0u) {
#if defined(__CCE_AICORE__) && !defined(__CCE_KT_TEST__)
        trap();
#endif
        return;
    }
    for (uint32_t i = 0u; i < p.topk; ++i) {
        out_idx_ub.SetValue(i, static_cast<int64_t>(kNanSentinelIndex));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
    copy_ub_to_gm_exact<int64_t>(row_out_idx, out_idx_ub, p.topk);
}

__aicore__ static inline uint32_t read_row_valid_len(const RowParamsC220& p, uint32_t row_idx) {
    if (p.end_ptr == nullptr) {
        return p.vocab_size;
    }
    __gm__ int32_t* ep = reinterpret_cast<__gm__ int32_t*>(p.end_ptr) + row_idx;
    dcci_single_line(reinterpret_cast<GM_ADDR>(ep));
    const int32_t raw = *reinterpret_cast<const volatile __gm__ int32_t*>(ep);
    const uint32_t u = static_cast<uint32_t>(raw);
    return (u < p.vocab_size) ? u : p.vocab_size;
}

__aicore__ static inline int32_t read_row_idx_offset(const RowParamsC220& p, uint32_t row_idx) {
    if (p.output_idx_offset == nullptr) {
        return 0;
    }
    __gm__ int32_t* op = reinterpret_cast<__gm__ int32_t*>(p.output_idx_offset) + row_idx;
    dcci_single_line(reinterpret_cast<GM_ADDR>(op));
    return *reinterpret_cast<const volatile __gm__ int32_t*>(op);
}

// =========================================================================
// BF16 TopK kernel body (dav-c220, int32 output indices, 162 KiB UB total)
// =========================================================================
__aicore__ static inline void run_bf16_row_c220(const RowParamsC220& p, AscendC::TPipe& pipe) {
    const uint32_t row_idx = AscendC::GetBlockIdx();
    const uint32_t valid_len = read_row_valid_len(p, row_idx);
    const int32_t idx_offset = read_row_idx_offset(p, row_idx);
    const uint32_t topk = p.topk;

    __gm__ uint16_t* row_in = reinterpret_cast<__gm__ uint16_t*>(p.input) +
                              static_cast<uint64_t>(row_idx) * p.stride_input_batch;
    __gm__ uint16_t* row_out_val = reinterpret_cast<__gm__ uint16_t*>(p.output_value) +
                                   static_cast<uint64_t>(row_idx) * p.stride_output_value_batch;
    __gm__ int32_t* row_out_idx = reinterpret_cast<__gm__ int32_t*>(p.output_index) +
                                  static_cast<uint64_t>(row_idx) * p.stride_output_index_batch;

    // Allocate all large >=8 KiB buffers first so every data buffer is >= 8 KiB aligned!
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_in0, buf_in1, buf_f32;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_tmp0, buf_tmp1, buf_cf32, buf_cidx;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_mask, buf_mask2;
    pipe.InitBuffer(buf_in0, kBf16InBytes);                   // 8 KiB (also aliases out_val)
    pipe.InitBuffer(buf_in1, kBf16InBytes);                   // 8 KiB
    pipe.InitBuffer(buf_f32, kPageSize * sizeof(float));      // 16 KiB (also aliases out_idx_i32)
    pipe.InitBuffer(buf_tmp0, kTmpBufBytes);                  // 32 KiB
    pipe.InitBuffer(buf_tmp1, kTmpBufBytes);                  // 32 KiB (page_idx[0..4095] + tmp_idx[4096..8191])
    pipe.InitBuffer(buf_cf32, kCandCap * sizeof(float));      // 32 KiB (exact f32 / bf16<<16 bits)
    pipe.InitBuffer(buf_cidx, kCandCap * sizeof(uint32_t));   // 32 KiB
    pipe.InitBuffer(buf_mask, kMaskBufBytes);                 // 1 KiB
    pipe.InitBuffer(buf_mask2, kMaskBufBytes);                // 1 KiB
    // Total = 162 KiB <= 176 KiB << 192 KiB physical UB

    auto in_u16_0 = buf_in0.Get<uint16_t>();
    auto in_u16_1 = buf_in1.Get<uint16_t>();
    auto f32_ub = buf_f32.Get<float>();
    auto tmp0_f32 = buf_tmp0.Get<float>();
    auto tmp1_u32 = buf_tmp1.Get<uint32_t>();
    auto tmp1_i32 = buf_tmp1.Get<int32_t>();
    auto cand_f32 = buf_cf32.Get<float>();
    auto cand_u32 = buf_cf32.Get<uint32_t>();
    auto cand_idx = buf_cidx.Get<uint32_t>();
    auto cand_idx_i32 = buf_cidx.Get<int32_t>();
    auto mask_u8 = buf_mask.Get<uint8_t>();
    auto mask_u16 = buf_mask.Get<uint16_t>();
    auto mask_u32 = buf_mask.Get<uint32_t>();
    auto mask2_u8 = buf_mask2.Get<uint8_t>();
    auto mask2_u16 = buf_mask2.Get<uint16_t>();
    auto mask2_u32 = buf_mask2.Get<uint32_t>();
    auto out_val_u16 = buf_in0.Get<uint16_t>();
    auto out_val_bf16 = buf_in0.Get<bfloat16_t>();
    auto out_idx_i32 = buf_f32.Get<int32_t>();

    uint32_t hist_256[kHistBins];
    bool has_nan = false;

    EventPackC220 ev{};
    alloc_events_c220(pipe, ev);

    // Fast path 1: short row (valid_len <= topk <= 4096 == kPageSize -> 1 single DMA)
    if (valid_len <= topk) {
        if (valid_len > 0u) {
            copy_gm_to_ub_fast<uint16_t>(in_u16_0, row_in, valid_len);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<AscendC::TEventID>(ev.mte2_s));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<AscendC::TEventID>(ev.mte2_s));
            for (uint32_t i = 0u; i < valid_len; ++i) {
                if (is_bf16_nan(in_u16_0.GetValue(i))) {
                    has_nan = true;
                }
                out_idx_i32.SetValue(i, static_cast<int32_t>(i) + idx_offset);
            }
        }
        if (has_nan) {
            AscendC::PipeBarrier<PIPE_ALL>();
            emit_nan_and_exit_i32(p, row_out_idx, out_idx_i32, ev);
        } else {
            const uint16_t fill_val = static_cast<uint16_t>(p.value_oob_fill_raw & 0xFFFFu);
            if (p.return_value != 0u) {
                for (uint32_t i = valid_len; i < topk; ++i) {
                    out_val_u16.SetValue(i, fill_val);
                }
            }
            for (uint32_t i = valid_len; i < topk; ++i) {
                out_idx_i32.SetValue(i, p.idx_oob_fill_value);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
            if (p.return_value != 0u) {
                copy_ub_to_gm_exact<uint16_t>(row_out_val, out_val_u16, topk);
            }
            copy_ub_to_gm_exact<int32_t>(row_out_idx, out_idx_i32, topk);
        }
        release_events_c220(pipe, ev);
        return;
    }

    // Main path: randomized 4096-elem pages, pure PIPE_V warmup + streaming + compaction
    const uint64_t seed = mix_seed_u64(row_idx, valid_len);
    ShufflePagePerm<kWarmupPages, kPageSize, 128u> perm(valid_len, seed);
    const uint32_t num_pages = perm.num_pages;

    // Warmup page 0 (guaranteed pr.len >= topk because kPageSize == 4096 >= kMaxTopkCap!)
    const PageRange pr0 = perm.get(0u);
    copy_gm_to_ub_fast<uint16_t>(in_u16_0, row_in + pr0.start, pr0.len);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(ev.mte2_v0));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(ev.mte2_v0));

    const uint32_t align0 = (pr0.len + 63u) & ~63u;
    auto bf16_view0 = in_u16_0.template ReinterpretCast<bfloat16_t>();
    AscendC::Cast(f32_ub, bf16_view0, AscendC::RoundMode::CAST_NONE, align0);
    AscendC::PipeBarrier<PIPE_V>();

    if (pipe_v_has_nan_f32(f32_ub, pr0.len, tmp0_f32, mask_u8, mask_u16, mask2_u16, mask2_u32)) {
        AscendC::PipeBarrier<PIPE_ALL>();
        emit_nan_and_exit_i32(p, row_out_idx, out_idx_i32, ev);
        release_events_c220(pipe, ev);
        return;
    }

    uint32_t cand_count = pr0.len;
    AscendC::DataCopy(cand_f32, f32_ub, (pr0.len + 7u) & ~7u);
    AscendC::CreateVecIndex(cand_idx_i32, static_cast<int32_t>(pr0.start), align0);
    AscendC::PipeBarrier<PIPE_V>();

    uint32_t thr_key = 0u;
    bool normal_mode = true;
    if (cand_count > topk) {
        thr_key = compact_candidates_pipe_v<true>(
            cand_f32, cand_idx, cand_count, topk, tmp0_f32, tmp1_u32,
            mask_u8, mask_u32, mask2_u8, mask2_u32, hist_256, ev, normal_mode);
        if (!normal_mode) {
            // Re-run exact bitwise radix select directly from intact raw in_u16_0 to preserve subnormals!
            AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            for (uint32_t i = 0u; i < pr0.len; ++i) {
                cand_u32.SetValue(i, static_cast<uint32_t>(in_u16_0.GetValue(i)) << 16u);
                cand_idx.SetValue(i, pr0.start + i);
            }
            cand_count = pr0.len;
            thr_key = scalar_radix_compact_u32_bits(cand_u32, cand_idx, cand_count, topk, hist_256, true);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
            const uint32_t tb = static_cast<uint32_t>(asc_key_to_bf16(static_cast<uint16_t>(thr_key))) << 16u;
            normal_mode = is_normal_or_inf_f32_bits(tb);
        }
    } else {
        thr_key = static_cast<uint32_t>(pipe_v_find_bf16_thr(
            cand_f32, cand_count, topk, tmp0_f32, mask_u8, mask_u32));
        const uint32_t tb = static_cast<uint32_t>(asc_key_to_bf16(static_cast<uint16_t>(thr_key))) << 16u;
        normal_mode = is_normal_or_inf_f32_bits(tb);
        if (!normal_mode) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            uint32_t min_k = 0xFFFFu;
            for (uint32_t i = 0u; i < pr0.len; ++i) {
                const uint16_t bits = in_u16_0.GetValue(i);
                cand_u32.SetValue(i, static_cast<uint32_t>(bits) << 16u);
                const uint32_t k = static_cast<uint32_t>(bf16_to_asc_key(bits));
                if (k < min_k) {
                    min_k = k;
                }
            }
            thr_key = min_k;
            AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        }
    }
    float thr_f32 = bf16_bits_to_f32(asc_key_to_bf16(static_cast<uint16_t>(thr_key)));

    // Early tightening trigger: keeps candidate bag small so threshold tightens logarithmically!
    // Always <= kCandCap - kPageSize (4096) so next page's <= 4096 survivors can NEVER overflow!
    const uint32_t compact_trigger =
        ((topk * 2u) > 1024u) ? (((topk * 2u) < (kCandCap - kPageSize)) ? (topk * 2u) : (kCandCap - kPageSize))
                              : 1024u;

    // Ensure in_u16_0 is released before streaming stage 0 overwrites it.
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(ev.v_mte2_0));
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(ev.v_mte2_0));

    const uint32_t rem_pages = num_pages - 1u;
    if (rem_pages > 0u) {
        PageRange cur_pr = perm.get(1u);
        copy_gm_to_ub_fast<uint16_t>(in_u16_0, row_in + cur_pr.start, cur_pr.len);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(ev.mte2_v0));

        const AscendC::GatherMaskParams gm = make_gm_counter_params();
        auto page_idx_i32 = tmp1_i32[0u];
        auto page_idx_u32 = tmp1_u32[0u];
        auto gathered_idx_u32 = tmp1_u32[kPageSize];

        for (uint32_t step = 0u; step < rem_pages; ++step) {
            const uint32_t cur_stage = step & 1u;
            AscendC::LocalTensor<uint16_t> cur_buf = (cur_stage == 0u) ? in_u16_0 : in_u16_1;
            AscendC::LocalTensor<uint16_t> nxt_buf = (cur_stage == 0u) ? in_u16_1 : in_u16_0;
            const auto cur_mte2_v = static_cast<AscendC::TEventID>((cur_stage == 0u) ? ev.mte2_v0 : ev.mte2_v1);
            const auto nxt_mte2_v = static_cast<AscendC::TEventID>((cur_stage == 0u) ? ev.mte2_v1 : ev.mte2_v0);
            const auto cur_v_mte2 = static_cast<AscendC::TEventID>((cur_stage == 0u) ? ev.v_mte2_0 : ev.v_mte2_1);
            const auto nxt_v_mte2 = static_cast<AscendC::TEventID>((cur_stage == 0u) ? ev.v_mte2_1 : ev.v_mte2_0);

            PageRange nxt_pr{};
            const bool has_next = (step + 1u) < rem_pages;
            if (has_next) {
                if (step >= 1u) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt_v_mte2);
                }
                nxt_pr = perm.get(1u + step + 1u);
                copy_gm_to_ub_fast<uint16_t>(nxt_buf, row_in + nxt_pr.start, nxt_pr.len);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt_mte2_v);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cur_mte2_v);

            if (!has_nan) {
                const uint32_t align_len = (cur_pr.len + 63u) & ~63u;
                const uint32_t mask_u16_cnt = ((align_len + 255u) & ~255u) >> 4u;
                auto bf16_view = cur_buf.template ReinterpretCast<bfloat16_t>();
                AscendC::Cast(f32_ub, bf16_view, AscendC::RoundMode::CAST_NONE, align_len);
                AscendC::PipeBarrier<PIPE_V>();

                if (normal_mode) {
                    // Normal finite / +/-inf threshold: ~(x <= thr_f32) is TRUE iff x > thr_f32 OR NaN!
                    AscendC::CompareScalar(mask_u8, f32_ub, thr_f32, AscendC::CMPMODE::LE, align_len);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Not(mask2_u16, mask_u16, static_cast<int32_t>(mask_u16_cnt));
                    AscendC::PipeBarrier<PIPE_V>();

                    uint64_t rsvd_cnt = 0ULL;
                    AscendC::GatherMask(tmp0_f32, f32_ub, mask2_u32, true, cur_pr.len, gm, rsvd_cnt);
                    AscendC::PipeBarrier<PIPE_V>();

                    if (rsvd_cnt > 0ULL) {
                        const uint32_t n_surv = static_cast<uint32_t>(rsvd_cnt);
                        // Check NaN only on the compact survivors (disjoint scratch tmp1_f32).
                        // Save mask2_u32? Wait: mask2_u32 is needed for GatherMask(idx)!
                        // So run GatherMask(idx) FIRST before pipe_v_has_nan_f32 reuses mask/mask2!
                        AscendC::CreateVecIndex(page_idx_i32, static_cast<int32_t>(cur_pr.start), align_len);
                        AscendC::PipeBarrier<PIPE_V>();
                        uint64_t rsvd_idx = 0ULL;
                        AscendC::GatherMask(gathered_idx_u32, page_idx_u32, mask2_u32, true, cur_pr.len, gm, rsvd_idx);
                        AscendC::PipeBarrier<PIPE_V>();

                        if (pipe_v_has_nan_f32(tmp0_f32, n_surv, f32_ub, mask_u8, mask_u16, mask2_u16, mask2_u32)) {
                            has_nan = true;
                        } else {
                            // Guaranteed cand_count + n_surv <= kCandCap because cand_count <= kCandCap - kPageSize!
                            append_pairs_aligned(cand_f32, cand_idx, cand_count, tmp0_f32, gathered_idx_u32, n_surv, ev);
                            if (cand_count > compact_trigger) {
                                thr_key = compact_candidates_pipe_v<true>(
                                    cand_f32, cand_idx, cand_count, topk, tmp0_f32, tmp1_u32,
                                    mask_u8, mask_u32, mask2_u8, mask2_u32, hist_256, ev, normal_mode);
                                thr_f32 = bf16_bits_to_f32(asc_key_to_bf16(static_cast<uint16_t>(thr_key)));
                            }
                        }
                    }
                } else {
                    // Rare zero/subnormal regime: exact raw uint16_t scan on cur_buf.
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
                    for (uint32_t off = 0u; off < cur_pr.len; ++off) {
                        const uint16_t bits = cur_buf.GetValue(off);
                        if (is_bf16_nan(bits)) {
                            has_nan = true;
                        } else {
                            const uint32_t k = static_cast<uint32_t>(bf16_to_asc_key(bits));
                            if (k > thr_key) {
                                if (cand_count >= kCandCap) {
                                    thr_key = scalar_radix_compact_u32_bits(
                                        cand_u32, cand_idx, cand_count, topk, hist_256, true);
                                }
                                if (k > thr_key) {
                                    cand_u32.SetValue(cand_count, static_cast<uint32_t>(bits) << 16u);
                                    cand_idx.SetValue(cand_count, cur_pr.start + off);
                                    ++cand_count;
                                }
                            }
                        }
                    }
                    if (!has_nan && cand_count > compact_trigger) {
                        thr_key = scalar_radix_compact_u32_bits(
                            cand_u32, cand_idx, cand_count, topk, hist_256, true);
                        const uint32_t tb = static_cast<uint32_t>(asc_key_to_bf16(static_cast<uint16_t>(thr_key))) << 16u;
                        thr_f32 = u32_as_f32(tb);
                        normal_mode = is_normal_or_inf_f32_bits(tb);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
                }
            }

            if (step + 2u < rem_pages) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cur_v_mte2);
            }
            cur_pr = nxt_pr;
        }
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    if (has_nan) {
        emit_nan_and_exit_i32(p, row_out_idx, out_idx_i32, ev);
        release_events_c220(pipe, ev);
        return;
    }

    if (cand_count > topk) {
        if (normal_mode) {
            thr_key = compact_candidates_pipe_v<true>(
                cand_f32, cand_idx, cand_count, topk, tmp0_f32, tmp1_u32,
                mask_u8, mask_u32, mask2_u8, mask2_u32, hist_256, ev, normal_mode);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            thr_key = scalar_radix_compact_u32_bits(cand_u32, cand_idx, cand_count, topk, hist_256, true);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        }
    }

    if (p.sorted_index != 0u && topk > 1u) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        scalar_heapsort_u32<false>(cand_u32, cand_idx, topk);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
    }

    // Pure PIPE_V CopyOut when idx_offset == 0 (zero scalar copy loops!)
    if (p.return_value != 0u) {
        if (normal_mode) {
            const uint32_t align_k = (topk + 63u) & ~63u;
            AscendC::Cast(out_val_bf16, cand_f32, AscendC::RoundMode::CAST_RINT, align_k);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
            copy_ub_to_gm_exact<uint16_t>(row_out_val, out_val_u16, topk);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            for (uint32_t i = 0u; i < topk; ++i) {
                out_val_u16.SetValue(i, static_cast<uint16_t>(cand_u32.GetValue(i) >> 16u));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
            copy_ub_to_gm_exact<uint16_t>(row_out_val, out_val_u16, topk);
        }
    }

    if (idx_offset == 0) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
        copy_ub_to_gm_exact<int32_t>(row_out_idx, cand_idx_i32, topk);
    } else {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        for (uint32_t i = 0u; i < topk; ++i) {
            out_idx_i32.SetValue(i, static_cast<int32_t>(cand_idx.GetValue(i)) + idx_offset);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
        copy_ub_to_gm_exact<int32_t>(row_out_idx, out_idx_i32, topk);
    }

    release_events_c220(pipe, ev);
}

// =========================================================================
// FP32 TopK kernel body (dav-c220, int32/int64 output, 162 KiB UB total)
// =========================================================================
__aicore__ static inline void run_fp32_row_c220(const RowParamsC220& p, AscendC::TPipe& pipe) {
    const uint32_t row_idx = AscendC::GetBlockIdx();
    const uint32_t valid_len = read_row_valid_len(p, row_idx);
    const int32_t idx_offset = read_row_idx_offset(p, row_idx);
    const uint32_t topk = p.topk;

    __gm__ uint32_t* row_in = reinterpret_cast<__gm__ uint32_t*>(p.input) +
                              static_cast<uint64_t>(row_idx) * p.stride_input_batch;
    __gm__ uint32_t* row_out_val = reinterpret_cast<__gm__ uint32_t*>(p.output_value) +
                                   static_cast<uint64_t>(row_idx) * p.stride_output_value_batch;
    __gm__ int32_t* row_out_idx_i32 = reinterpret_cast<__gm__ int32_t*>(p.output_index) +
                                      static_cast<uint64_t>(row_idx) * p.stride_output_index_batch;
    __gm__ int64_t* row_out_idx_i64 = reinterpret_cast<__gm__ int64_t*>(p.output_index) +
                                      static_cast<uint64_t>(row_idx) * p.stride_output_index_batch;

    // Allocate all large >=16 KiB buffers first so every data buffer is >= 16 KiB aligned!
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_in0, buf_in1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_tmp0, buf_tmp1, buf_cf32, buf_cidx;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_mask, buf_mask2;
    pipe.InitBuffer(buf_in0, kFp32InBytes);                   // 16 KiB (post-loop out_val_u32)
    pipe.InitBuffer(buf_in1, kFp32InBytes);                   // 16 KiB (post-loop out_idx_i32)
    pipe.InitBuffer(buf_tmp0, kTmpBufBytes);                  // 32 KiB (post-loop out_idx_i64 & Sort32 ping)
    pipe.InitBuffer(buf_tmp1, kTmpBufBytes);                  // 32 KiB (page_idx + tmp_idx & Sort32 pong)
    pipe.InitBuffer(buf_cf32, kCandCap * sizeof(float));      // 32 KiB
    pipe.InitBuffer(buf_cidx, kCandCap * sizeof(uint32_t));   // 32 KiB
    pipe.InitBuffer(buf_mask, kMaskBufBytes);                 // 1 KiB
    pipe.InitBuffer(buf_mask2, kMaskBufBytes);                // 1 KiB
    // Total = 162 KiB <= 176 KiB << 192 KiB physical UB

    auto in_u32_0 = buf_in0.Get<uint32_t>();
    auto in_u32_1 = buf_in1.Get<uint32_t>();
    auto in_f32_0 = buf_in0.Get<float>();
    auto tmp0_f32 = buf_tmp0.Get<float>();
    auto tmp1_f32 = buf_tmp1.Get<float>();
    auto tmp1_u32 = buf_tmp1.Get<uint32_t>();
    auto tmp1_i32 = buf_tmp1.Get<int32_t>();
    auto cand_f32 = buf_cf32.Get<float>();
    auto cand_u32 = buf_cf32.Get<uint32_t>();
    auto cand_idx = buf_cidx.Get<uint32_t>();
    auto cand_idx_i32 = buf_cidx.Get<int32_t>();
    auto mask_u8 = buf_mask.Get<uint8_t>();
    auto mask_u16 = buf_mask.Get<uint16_t>();
    auto mask_u32 = buf_mask.Get<uint32_t>();
    auto mask2_u8 = buf_mask2.Get<uint8_t>();
    auto mask2_u16 = buf_mask2.Get<uint16_t>();
    auto mask2_u32 = buf_mask2.Get<uint32_t>();
    auto out_val_u32 = buf_in0.Get<uint32_t>();
    auto out_idx_i32 = buf_in1.Get<int32_t>();
    auto out_idx_i64 = buf_tmp0.Get<int64_t>();  // 32 KiB = 4096 * int64_t

    uint32_t hist_256[kHistBins];
    bool has_nan = false;

    EventPackC220 ev{};
    alloc_events_c220(pipe, ev);

    // Fast path 1: short row (valid_len <= topk <= 4096 == kPageSize -> 1 single DMA)
    if (valid_len <= topk) {
        bool has_subnormal = false;
        bool has_neg_inf = false;
        if (valid_len > 0u) {
            copy_gm_to_ub_fast<uint32_t>(in_u32_0, row_in, valid_len);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<AscendC::TEventID>(ev.mte2_s));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<AscendC::TEventID>(ev.mte2_s));
            for (uint32_t i = 0u; i < valid_len; ++i) {
                const uint32_t bits = in_u32_0.GetValue(i);
                if (is_fp32_nan(bits)) {
                    has_nan = true;
                }
                if ((bits & 0x7FFFFFFFu) < 0x00800000u && (bits & 0x7FFFFFFFu) != 0u) {
                    has_subnormal = true;
                }
                if (bits == 0xFF800000u) {
                    has_neg_inf = true;
                }
                cand_u32.SetValue(i, bits);
                cand_idx.SetValue(i, i);
            }
        }
        if (has_nan) {
            AscendC::PipeBarrier<PIPE_ALL>();
            if (p.out_idx_int64 != 0u) {
                emit_nan_and_exit_i64(p, row_out_idx_i64, out_idx_i64, ev);
            } else {
                emit_nan_and_exit_i32(p, row_out_idx_i32, out_idx_i32, ev);
            }
            release_events_c220(pipe, ev);
            return;
        }
        if (p.sorted_value != 0u && valid_len > 1u) {
            if (valid_len > 32u && !has_subnormal && (((valid_len & 31u) == 0u) || !has_neg_inf)) {
                AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
                pipe_v_sort_desc_fp32(cand_f32, cand_idx, valid_len, tmp0_f32, tmp1_f32, ev);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            } else {
                for (uint32_t i = 0u; i < valid_len; ++i) {
                    cand_u32.SetValue(i, fp32_to_asc_key(cand_u32.GetValue(i)));
                }
                scalar_heapsort_u32<true>(cand_u32, cand_idx, valid_len);
                for (uint32_t i = 0u; i < valid_len; ++i) {
                    cand_u32.SetValue(i, asc_key_to_fp32(cand_u32.GetValue(i)));
                }
            }
        }
        for (uint32_t i = 0u; i < valid_len; ++i) {
            if (p.return_value != 0u) {
                out_val_u32.SetValue(i, cand_u32.GetValue(i));
            }
            const int32_t shifted = static_cast<int32_t>(cand_idx.GetValue(i)) + idx_offset;
            if (p.out_idx_int64 != 0u) {
                out_idx_i64.SetValue(i, static_cast<int64_t>(shifted));
            } else {
                out_idx_i32.SetValue(i, shifted);
            }
        }
        for (uint32_t i = valid_len; i < topk; ++i) {
            if (p.return_value != 0u) {
                out_val_u32.SetValue(i, p.value_oob_fill_raw);
            }
            if (p.out_idx_int64 != 0u) {
                out_idx_i64.SetValue(i, static_cast<int64_t>(p.idx_oob_fill_value));
            } else {
                out_idx_i32.SetValue(i, p.idx_oob_fill_value);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
        if (p.return_value != 0u) {
            copy_ub_to_gm_exact<uint32_t>(row_out_val, out_val_u32, topk);
        }
        if (p.out_idx_int64 != 0u) {
            copy_ub_to_gm_exact<int64_t>(row_out_idx_i64, out_idx_i64, topk);
        } else {
            copy_ub_to_gm_exact<int32_t>(row_out_idx_i32, out_idx_i32, topk);
        }
        release_events_c220(pipe, ev);
        return;
    }

    // Main path: randomized 4096-elem pages, pure PIPE_V warmup + streaming + compaction + Sort32
    const uint64_t seed = mix_seed_u64(row_idx, valid_len);
    ShufflePagePerm<kWarmupPages, kPageSize, 128u> perm(valid_len, seed);
    const uint32_t num_pages = perm.num_pages;

    const PageRange pr0 = perm.get(0u);
    copy_gm_to_ub_fast<uint32_t>(in_u32_0, row_in + pr0.start, pr0.len);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(ev.mte2_v0));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(ev.mte2_v0));

    if (pipe_v_has_nan_f32(in_f32_0, pr0.len, tmp0_f32, mask_u8, mask_u16, mask2_u16, mask2_u32)) {
        AscendC::PipeBarrier<PIPE_ALL>();
        if (p.out_idx_int64 != 0u) {
            emit_nan_and_exit_i64(p, row_out_idx_i64, out_idx_i64, ev);
        } else {
            emit_nan_and_exit_i32(p, row_out_idx_i32, out_idx_i32, ev);
        }
        release_events_c220(pipe, ev);
        return;
    }

    const uint32_t align0 = (pr0.len + 63u) & ~63u;
    uint32_t cand_count = pr0.len;
    AscendC::DataCopy(cand_f32, in_f32_0, (pr0.len + 7u) & ~7u);
    AscendC::CreateVecIndex(cand_idx_i32, static_cast<int32_t>(pr0.start), align0);
    AscendC::PipeBarrier<PIPE_V>();

    uint32_t thr_key = 0u;
    bool normal_mode = true;
    if (cand_count > topk) {
        thr_key = compact_candidates_pipe_v<false>(
            cand_f32, cand_idx, cand_count, topk, tmp0_f32, tmp1_u32,
            mask_u8, mask_u32, mask2_u8, mask2_u32, hist_256, ev, normal_mode);
    } else {
        thr_key = pipe_v_find_fp32_thr(cand_f32, cand_count, topk, tmp0_f32, mask_u8, mask_u32);
        const uint32_t tb = asc_key_to_fp32(thr_key);
        normal_mode = is_normal_or_inf_f32_bits(tb);
        if (!normal_mode) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            uint32_t min_k = 0xFFFFFFFFu;
            for (uint32_t i = 0u; i < cand_count; ++i) {
                const uint32_t k = fp32_to_asc_key(cand_u32.GetValue(i));
                if (k < min_k) {
                    min_k = k;
                }
            }
            thr_key = min_k;
            AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        }
    }
    float thr_f32 = u32_as_f32(asc_key_to_fp32(thr_key));

    const uint32_t compact_trigger =
        ((topk * 2u) > 1024u) ? (((topk * 2u) < (kCandCap - kPageSize)) ? (topk * 2u) : (kCandCap - kPageSize))
                              : 1024u;

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(ev.v_mte2_0));
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(static_cast<AscendC::TEventID>(ev.v_mte2_0));

    const uint32_t rem_pages = num_pages - 1u;
    if (rem_pages > 0u) {
        PageRange cur_pr = perm.get(1u);
        copy_gm_to_ub_fast<uint32_t>(in_u32_0, row_in + cur_pr.start, cur_pr.len);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(ev.mte2_v0));

        const AscendC::GatherMaskParams gm = make_gm_counter_params();
        auto page_idx_i32 = tmp1_i32[0u];
        auto page_idx_u32 = tmp1_u32[0u];
        auto gathered_idx_u32 = tmp1_u32[kPageSize];

        for (uint32_t step = 0u; step < rem_pages; ++step) {
            const uint32_t cur_stage = step & 1u;
            AscendC::LocalTensor<uint32_t> cur_buf = (cur_stage == 0u) ? in_u32_0 : in_u32_1;
            AscendC::LocalTensor<uint32_t> nxt_buf = (cur_stage == 0u) ? in_u32_1 : in_u32_0;
            const auto cur_mte2_v = static_cast<AscendC::TEventID>((cur_stage == 0u) ? ev.mte2_v0 : ev.mte2_v1);
            const auto nxt_mte2_v = static_cast<AscendC::TEventID>((cur_stage == 0u) ? ev.mte2_v1 : ev.mte2_v0);
            const auto cur_v_mte2 = static_cast<AscendC::TEventID>((cur_stage == 0u) ? ev.v_mte2_0 : ev.v_mte2_1);
            const auto nxt_v_mte2 = static_cast<AscendC::TEventID>((cur_stage == 0u) ? ev.v_mte2_1 : ev.v_mte2_0);

            PageRange nxt_pr{};
            const bool has_next = (step + 1u) < rem_pages;
            if (has_next) {
                if (step >= 1u) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt_v_mte2);
                }
                nxt_pr = perm.get(1u + step + 1u);
                copy_gm_to_ub_fast<uint32_t>(nxt_buf, row_in + nxt_pr.start, nxt_pr.len);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt_mte2_v);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cur_mte2_v);

            if (!has_nan) {
                auto cur_f32 = cur_buf.template ReinterpretCast<float>();
                if (normal_mode) {
                    const uint32_t align_len = (cur_pr.len + 63u) & ~63u;
                    const uint32_t mask_u16_cnt = ((align_len + 255u) & ~255u) >> 4u;
                    AscendC::CompareScalar(mask_u8, cur_f32, thr_f32, AscendC::CMPMODE::LE, align_len);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Not(mask2_u16, mask_u16, static_cast<int32_t>(mask_u16_cnt));
                    AscendC::PipeBarrier<PIPE_V>();

                    uint64_t rsvd_cnt = 0ULL;
                    AscendC::GatherMask(tmp0_f32, cur_f32, mask2_u32, true, cur_pr.len, gm, rsvd_cnt);
                    AscendC::PipeBarrier<PIPE_V>();

                    if (rsvd_cnt > 0ULL) {
                        const uint32_t n_surv = static_cast<uint32_t>(rsvd_cnt);
                        AscendC::CreateVecIndex(page_idx_i32, static_cast<int32_t>(cur_pr.start), align_len);
                        AscendC::PipeBarrier<PIPE_V>();
                        uint64_t rsvd_idx = 0ULL;
                        AscendC::GatherMask(gathered_idx_u32, page_idx_u32, mask2_u32, true, cur_pr.len, gm, rsvd_idx);
                        AscendC::PipeBarrier<PIPE_V>();

                        // Use page_idx_u32 (first 16 KiB of tmp1) as disjoint scratch for NaN check on tmp0_f32!
                        if (pipe_v_has_nan_f32(tmp0_f32, n_surv, tmp1_f32, mask_u8, mask_u16, mask2_u16, mask2_u32)) {
                            has_nan = true;
                        } else {
                            append_pairs_aligned(cand_f32, cand_idx, cand_count, tmp0_f32, gathered_idx_u32, n_surv, ev);
                            if (cand_count > compact_trigger) {
                                thr_key = compact_candidates_pipe_v<false>(
                                    cand_f32, cand_idx, cand_count, topk, tmp0_f32, tmp1_u32,
                                    mask_u8, mask_u32, mask2_u8, mask2_u32, hist_256, ev, normal_mode);
                                thr_f32 = u32_as_f32(asc_key_to_fp32(thr_key));
                            }
                        }
                    }
                } else {
                    // Rare zero/subnormal regime: exact bitwise scan on cur_buf.
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
                    for (uint32_t off = 0u; off < cur_pr.len; ++off) {
                        const uint32_t bits = cur_buf.GetValue(off);
                        if (is_fp32_nan(bits)) {
                            has_nan = true;
                        } else {
                            const uint32_t k = fp32_to_asc_key(bits);
                            if (k > thr_key) {
                                if (cand_count >= kCandCap) {
                                    thr_key = scalar_radix_compact_u32_bits(
                                        cand_u32, cand_idx, cand_count, topk, hist_256, false);
                                }
                                if (k > thr_key) {
                                    cand_u32.SetValue(cand_count, bits);
                                    cand_idx.SetValue(cand_count, cur_pr.start + off);
                                    ++cand_count;
                                }
                            }
                        }
                    }
                    if (!has_nan && cand_count > compact_trigger) {
                        thr_key = scalar_radix_compact_u32_bits(
                            cand_u32, cand_idx, cand_count, topk, hist_256, false);
                        const uint32_t tb = asc_key_to_fp32(thr_key);
                        thr_f32 = u32_as_f32(tb);
                        normal_mode = is_normal_or_inf_f32_bits(tb);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
                }
            }

            if (step + 2u < rem_pages) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cur_v_mte2);
            }
            cur_pr = nxt_pr;
        }
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    if (has_nan) {
        if (p.out_idx_int64 != 0u) {
            emit_nan_and_exit_i64(p, row_out_idx_i64, out_idx_i64, ev);
        } else {
            emit_nan_and_exit_i32(p, row_out_idx_i32, out_idx_i32, ev);
        }
        release_events_c220(pipe, ev);
        return;
    }

    if (cand_count > topk) {
        if (normal_mode) {
            thr_key = compact_candidates_pipe_v<false>(
                cand_f32, cand_idx, cand_count, topk, tmp0_f32, tmp1_u32,
                mask_u8, mask_u32, mask2_u8, mask2_u32, hist_256, ev, normal_mode);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            thr_key = scalar_radix_compact_u32_bits(cand_u32, cand_idx, cand_count, topk, hist_256, false);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
            normal_mode = is_normal_or_inf_f32_bits(asc_key_to_fp32(thr_key));
        }
    }

    if (topk > 1u) {
        if (p.sorted_value != 0u) {
            const uint32_t thr_bits = asc_key_to_fp32(thr_key);
            const bool all_ge_pos_flt_min = ((thr_bits & 0x80000000u) == 0u) && (thr_bits >= 0x00800000u);
            bool no_subnormals_in_topk = all_ge_pos_flt_min;
            if (!no_subnormals_in_topk && normal_mode) {
                // If thr <= -FLT_MIN and zero selected elements are >= -FLT_MIN, all topk are < -FLT_MIN (no subnormals!).
                const float neg_flt_min = u32_as_f32(0x80800000u);
                no_subnormals_in_topk = (pipe_v_count_ge_f32(
                    cand_f32, topk, neg_flt_min, tmp0_f32, mask_u8, mask_u32) == 0u);
            }
            const bool can_vec_sort = normal_mode && no_subnormals_in_topk &&
                                      (((topk & 31u) == 0u) || (thr_bits != 0xFF800000u));
            if (can_vec_sort) {
                pipe_v_sort_desc_fp32(cand_f32, cand_idx, topk, tmp0_f32, tmp1_f32, ev);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
                for (uint32_t i = 0u; i < topk; ++i) {
                    cand_u32.SetValue(i, fp32_to_asc_key(cand_u32.GetValue(i)));
                }
                scalar_heapsort_u32<true>(cand_u32, cand_idx, topk);
                for (uint32_t i = 0u; i < topk; ++i) {
                    cand_u32.SetValue(i, asc_key_to_fp32(cand_u32.GetValue(i)));
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
            }
        } else if (p.sorted_index != 0u) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
            scalar_heapsort_u32<false>(cand_u32, cand_idx, topk);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(static_cast<AscendC::TEventID>(ev.s_v));
        }
    }

    // Pure PIPE_V direct CopyOut (zero scalar copy loop on common idx_offset == 0 path!)
    if (p.return_value != 0u) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
        copy_ub_to_gm_exact<uint32_t>(row_out_val, cand_u32, topk);
    }

    if (idx_offset == 0) {
        if (p.out_idx_int64 != 0u) {
            const uint32_t align_k64 = (topk + 31u) & ~31u;
            AscendC::Cast(out_idx_i64, cand_idx_i32, AscendC::RoundMode::CAST_NONE, align_k64);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
            copy_ub_to_gm_exact<int64_t>(row_out_idx_i64, out_idx_i64, topk);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(ev.v_mte3));
            copy_ub_to_gm_exact<int32_t>(row_out_idx_i32, cand_idx_i32, topk);
        }
    } else {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(static_cast<AscendC::TEventID>(ev.v_s));
        if (p.out_idx_int64 != 0u) {
            for (uint32_t i = 0u; i < topk; ++i) {
                out_idx_i64.SetValue(i, static_cast<int64_t>(static_cast<int32_t>(cand_idx.GetValue(i)) + idx_offset));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
            copy_ub_to_gm_exact<int64_t>(row_out_idx_i64, out_idx_i64, topk);
        } else {
            for (uint32_t i = 0u; i < topk; ++i) {
                out_idx_i32.SetValue(i, static_cast<int32_t>(cand_idx.GetValue(i)) + idx_offset);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(static_cast<AscendC::TEventID>(ev.s_mte3));
            copy_ub_to_gm_exact<int32_t>(row_out_idx_i32, out_idx_i32, topk);
        }
    }

    release_events_c220(pipe, ev);
}

}  // namespace deepselect_c220
