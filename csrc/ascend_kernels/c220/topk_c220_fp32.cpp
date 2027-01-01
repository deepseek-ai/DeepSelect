// Ascend 910B/910C (dav-c220) FP32 TopK translation unit.
// Strictly ONE __global__ entry per TU (zero COMDAT collision on CANN 9.0.0).

#include "c220_bridge.h"
#include "topk_c220_impl.h"

extern "C" __global__ __aicore__ void deepselect_c220_fp32_kernel(
    GM_ADDR input,
    GM_ADDR output_value,
    GM_ADDR output_index,
    GM_ADDR end_ptr,
    GM_ADDR output_idx_offset,
    uint64_t stride_input_batch,
    uint64_t stride_output_value_batch,
    uint64_t stride_output_index_batch,
    uint32_t vocab_size,
    uint32_t topk,
    uint32_t sorted_value,
    uint32_t sorted_index,
    uint32_t return_value,
    uint32_t out_idx_int64,
    int32_t idx_oob_fill_value,
    uint32_t value_oob_fill_bits,
    uint32_t abort_when_nan_found
) {
    AscendC::TPipe pipe;
    deepselect_c220::RowParamsC220 params{};
    params.input = input;
    params.output_value = output_value;
    params.output_index = output_index;
    params.end_ptr = end_ptr;
    params.output_idx_offset = output_idx_offset;
    params.stride_input_batch = stride_input_batch;
    params.stride_output_value_batch = stride_output_value_batch;
    params.stride_output_index_batch = stride_output_index_batch;
    params.vocab_size = vocab_size;
    params.topk = topk;
    params.sorted_value = sorted_value;
    params.sorted_index = sorted_index;
    params.return_value = return_value;
    params.out_idx_int64 = out_idx_int64;
    params.idx_oob_fill_value = idx_oob_fill_value;
    params.value_oob_fill_raw = value_oob_fill_bits;
    params.abort_when_nan_found = abort_when_nan_found;
    deepselect_c220::run_fp32_row_c220(params, pipe);
}

#ifndef __CCE_KT_TEST__
extern "C" int deepselect_c220_launch_fp32(
    uint32_t batch_size,
    uint32_t vocab_size,
    uint32_t topk,
    const void* input,
    void* output_value,
    void* output_index,
    const int32_t* end_ptr,
    const int32_t* output_idx_offset,
    uint64_t stride_input_batch,
    uint64_t stride_output_value_batch,
    uint64_t stride_output_index_batch,
    uint32_t sorted_value,
    uint32_t sorted_index,
    uint32_t return_value,
    uint32_t out_idx_int64,
    int32_t idx_oob_fill_value,
    float value_oob_fill_value,
    uint32_t abort_when_nan_found,
    void* stream
) {
    if (batch_size == 0u) {
        return 0;
    }
    const uint32_t fill_bits = deep_select_common::f32_as_u32(value_oob_fill_value);
    deepselect_c220_fp32_kernel<<<batch_size, nullptr, stream>>>(
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(input)),
        reinterpret_cast<uint8_t*>(output_value),
        reinterpret_cast<uint8_t*>(output_index),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(end_ptr)),
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(output_idx_offset)),
        stride_input_batch,
        stride_output_value_batch,
        stride_output_index_batch,
        vocab_size,
        topk,
        sorted_value,
        sorted_index,
        return_value,
        out_idx_int64,
        idx_oob_fill_value,
        fill_bits,
        abort_when_nan_found);
    return 0;
}
#endif
