#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// C ABI bridge between the PyTorch C++ extension (built with host g++) and the
// bare-metal Ascend C dav-c220 kernel library (built via CANN ascendc.cmake).
// Keeping a pure C interface eliminates bisheng -std=c++20 host header conflicts.
int deepselect_c220_launch_bf16(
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
    uint32_t sorted_index,
    uint32_t return_value,
    int32_t idx_oob_fill_value,
    uint16_t value_oob_fill_bits,
    uint32_t abort_when_nan_found,
    void* stream
);

int deepselect_c220_launch_fp32(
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
);

#ifdef __cplusplus
}
#endif
