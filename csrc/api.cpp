#include <cstdlib>
#include <limits>

#include <torch/extension.h>

#include "dispatch_utils.h"
#include "structs.h"

#ifdef DEEP_SELECT_IS_BUILD_ON_CUDA

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>

#include "kerutils/supplemental/torch_tensors.h"

#include "cuda_kernels/config.h"
#include "cuda_kernels/v3/topk_select.h"
#include "cuda_kernels/v3_fp32/topk_select.h"
#include "cuda_kernels/v3_cluster/topk_select.h"

#elif defined(DEEP_SELECT_IS_BUILD_ON_ASCEND)

#include <ATen/ScalarType.h>
#include <c10/util/BFloat16.h>

#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "kerutils/supplemental/torch_tensors.h"

#if defined(DEEP_SELECT_ASCEND_C220)
#include "ascend_kernels/c220/c220_bridge.h"
#else
#include "ascend_kernels/bf16/kernel.h"
#include "ascend_kernels/fp32/kernel.h"
#endif

#else
#error "Exactly one of DEEP_SELECT_IS_BUILD_ON_CUDA / DEEP_SELECT_IS_BUILD_ON_ASCEND must be defined (see setup.py)"
#endif

void topk(
    torch::Tensor &input,
    int topk,
    c10::optional<torch::Tensor> &begin,
    c10::optional<torch::Tensor> &end,
    bool sorted_value,
    bool sorted_index,
    c10::optional<torch::Tensor> &output_value,
    torch::Tensor &output_index,
    c10::optional<torch::Tensor> &output_idx_offset,
    int idx_oob_fill_value,
    float value_oob_fill_value,
    bool return_value,
    bool abort_when_nan_found
) {
    int64_t batch_size = input.size(0);
    int64_t vocab_size = input.size(1);
    at::ScalarType value_t = input.scalar_type();
    at::ScalarType output_index_t = output_index.scalar_type();

    TORCH_CHECK(topk > 0, "topk must > 0");
    TORCH_CHECK(topk <= 4096, "topk must be <= 4096");
    TORCH_CHECK((uint64_t)batch_size <= std::numeric_limits<uint32_t>::max(),
                "batch size exceeds uint32 capacity");
    TORCH_CHECK(!(sorted_value && !return_value), "`return_value` must be enabled when `sorted_value` is True");
    TORCH_CHECK(!(sorted_value && sorted_index), "`sorted_value` and `sorted_index` cannot be used at the same time");
    TORCH_CHECK(!begin.has_value(), "`begin` is not supported currently");
    if (return_value) {
        TORCH_CHECK(output_value.has_value(), "`output_value` must not be `None` when `return_value` is True");
    } else {
        TORCH_CHECK(!output_value.has_value(), "`output_value` must be `None` when `return_value` is False");
    }

    KU_CHECK_DEVICE(input);
    KU_CHECK_DEVICE(begin);
    KU_CHECK_DEVICE(end);
    KU_CHECK_DEVICE(output_value);
    KU_CHECK_DEVICE(output_index);
    KU_CHECK_DEVICE(output_idx_offset);

    KU_CHECK_SHAPE(input, batch_size, vocab_size);
    KU_CHECK_SHAPE(begin, batch_size);
    KU_CHECK_SHAPE(end, batch_size);
    KU_CHECK_SHAPE(output_value, batch_size, topk);
    KU_CHECK_SHAPE(output_index, batch_size, topk);
    KU_CHECK_SHAPE(output_idx_offset, batch_size);

    KU_CHECK_DTYPE(input, value_t);
    KU_CHECK_DTYPE(begin, at::kInt);
    KU_CHECK_DTYPE(end, at::kInt);
    KU_CHECK_DTYPE(output_value, value_t);
    KU_CHECK_DTYPE(output_index, output_index_t);
    KU_CHECK_DTYPE(output_idx_offset, at::kInt);

    KU_CHECK_LAST_DIM_CONTIGUOUS(input);
    KU_CHECK_CONTIGUOUS(begin);
    KU_CHECK_CONTIGUOUS(end);
    KU_CHECK_LAST_DIM_CONTIGUOUS(output_value);
    KU_CHECK_LAST_DIM_CONTIGUOUS(output_index);
    KU_CHECK_CONTIGUOUS(output_idx_offset);

    auto check_dim0_stride = [&](const char tensor_name[], torch::Tensor &tensor, uint32_t alignment_requirement_bytes) {
        int64_t cur_stride = tensor.stride(0);
        uint64_t itemsize = tensor.dtype().itemsize();
        TORCH_CHECK(cur_stride * itemsize % alignment_requirement_bytes == 0,
            tensor_name, ".stride(0) (currently ", cur_stride,
            " numbers) must be a multiple of ", alignment_requirement_bytes,
            " Bytes (", alignment_requirement_bytes / itemsize, " numbers)");
    };
    check_dim0_stride("input", input, INPUT_STRIDE_ALIGNMENT_REQUIREMENT);
    check_dim0_stride("output_index", output_index, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT);
    if (output_value.has_value()) {
        check_dim0_stride("value", *output_value, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT);
    }

    TopkSelectArgs args = {
        (uint32_t)batch_size,
        (uint32_t)vocab_size,
        (uint32_t)topk,

        input.data_ptr(),
        ku::get_optional_tensor_ptr<void>(output_value),
        output_index.data_ptr(),
        ku::get_optional_tensor_ptr<int>(begin),
        ku::get_optional_tensor_ptr<int>(end),
        ku::get_optional_tensor_ptr<int>(output_idx_offset),

        (uint64_t)input.stride(0),
        output_value.has_value() ? (uint64_t)output_value->stride(0) : 0,
        (uint64_t)output_index.stride(0),

        sorted_value, sorted_index, return_value,
        idx_oob_fill_value, value_oob_fill_value, abort_when_nan_found
    };

#ifdef DEEP_SELECT_IS_BUILD_ON_CUDA
    cudaDeviceProp *device_prop = at::cuda::getDeviceProperties(at::cuda::current_device());
    TORCH_CHECK(device_prop != nullptr);
    args.shared_memory_size_per_sm = device_prop->sharedMemPerBlockOptin;
    args.stream = at::cuda::getCurrentCUDAStream().stream();
#else
    // Ascend writes 16-bit bf16 lanes directly, so it takes the pre-rounded bit pattern.
    args.value_oob_fill_bits = c10::BFloat16(static_cast<float>(value_oob_fill_value)).x;
    args.stream = c10_npu::getCurrentNPUStream();
#endif

    // Backend dispatch
#ifdef DEEP_SELECT_IS_BUILD_ON_CUDA
    TORCH_CHECK(value_t == at::kBFloat16 || value_t == at::kFloat, "input dtype must be bfloat16 or float32");
    // Contract: sorted_value is a 32-bit-value-only feature.
    TORCH_CHECK(!(sorted_value && value_t == at::kBFloat16), "`sorted_value` is only supported for float32 input");

    uint32_t num_sm = device_prop->multiProcessorCount;
    uint32_t num_waves = (uint32_t)(batch_size + num_sm - 1) / num_sm;

    if (value_t == at::kBFloat16) {
        TORCH_CHECK((uint32_t)vocab_size < MAX_VOCAB_SIZE,
                    "vocab_size must be < 2^23 for bfloat16 input");
        if (batch_size <= 6 && (uint32_t)vocab_size >= 512u * 1024u && topk <= 1024) {  // TODO Tune
            INTEGER_TYPE_SWITCH(output_index_t, OutIdxT, [&]() {
                BOOL_SWITCH(sorted_index, SORTED_INDEX, [&]() {
                    BOOL_SWITCH(return_value, RETURN_VALUE, [&]() {
                        topk_select_bf16_cluster::run_topk_select_kernel<
                            TopkSelectConfig<nv_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, 1024, 256, 1, 4096, 4096, 16, 512, 16>>(args);
                    });
                });
            });
        } else {
            INTEGER_TYPE_SWITCH(output_index_t, OutIdxT, [&]() {
                BOOL_SWITCH(sorted_index, SORTED_INDEX, [&]() {
                    BOOL_SWITCH(return_value, RETURN_VALUE, [&]() {
                        //   wave == 1 -> occ1 (512t / B8192 / B2 4096 / TMA5 rounds)
                        //   otherwise -> occ2 (256t / B4096 / B2 4096 / TMA3 or 4)
                        auto dispatch = [&]<uint32_t MAX_TOPK>() {
                            if (num_waves == 1)
                                topk_select_bf16_normal::run_topk_select_kernel<TopkSelectConfig<nv_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, MAX_TOPK, 512, 1, 8192, 4096, 5>>(args);
                            else if constexpr (MAX_TOPK <= 512)
                                topk_select_bf16_normal::run_topk_select_kernel<TopkSelectConfig<nv_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, MAX_TOPK, 256, 2, 4096, 4096, 4>>(args);
                            else
                                topk_select_bf16_normal::run_topk_select_kernel<TopkSelectConfig<nv_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, MAX_TOPK, 256, 2, 4096, 4096, 3>>(args);
                        };
                        if (topk <= 512) {
                            dispatch.template operator()<512>();
                        } else if (topk <= 1024) {
                            dispatch.template operator()<1024>();
                        } else {
                            // Big-topk coverage tier, topk in (1024, 4096]: one correctness-only tuple
                            // (512t / occ1 / B8192 / B2 4096 / TMA3 / max_topk 4096), no wave split.
                            topk_select_bf16_normal::run_topk_select_kernel<TopkSelectConfig<nv_bfloat16, OutIdxT, false, SORTED_INDEX, RETURN_VALUE, 4096, 512, 1, 8192, 4096, 3>>(args);
                        }
                    });
                });
            });
        }
    } else {
        TORCH_CHECK((uint32_t)vocab_size < MAX_VOCAB_SIZE,
                    "vocab_size must be < 2^23 for float32 input");

        INTEGER_TYPE_SWITCH(output_index_t, OutIdxT, [&]() {
            auto dispatch = [&]<bool SORTED_VALUE, bool SORTED_INDEX, bool RETURN_VALUE>() {
                // One place for every fp32 tier: (MAX_TOPK, NUM_THREADS, OCCUPANCY, B, RT, TMA_DEPTH)
                auto launch = [&]<uint32_t MAX_TOPK, uint32_t NUM_THREADS, uint32_t OCCUPANCY,
                                  uint32_t B, uint32_t RT, uint32_t TMA_DEPTH>() {
                    topk_select_fp32::run_topk_select_kernel<
                        TopkSelectConfig<float, OutIdxT, SORTED_VALUE, SORTED_INDEX, RETURN_VALUE,
                                         MAX_TOPK, NUM_THREADS, OCCUPANCY, B, RT, TMA_DEPTH>>(args);
                };
                //   topk <= 128: small-topk for sampling 256t / 2 CTAs per SM / B=4096
                //   topk <= 1024: 512t / occ1 / B=8192 / RT=4096 / TMA3
                //   topk >  1024: 256t / occ1 / B=4096 / RT=4096 / TMA3 (correctness-only coverage tier)
                if (topk <= 128) {
                    if constexpr (SORTED_VALUE) {
                        launch.template operator()<256, 256, 2, 4096, 768, 4>();
                    } else if constexpr (SORTED_INDEX) {
                        launch.template operator()<256, 256, 2, 4096, 4096, 2>();
                    } else {
                        launch.template operator()<256, 256, 2, 4096, 768, 4>();
                    }
                } else if (topk <= 512) {
                    launch.template operator()<512, 512, 1, 8192, 4096, 3>();
                } else if (topk <= 1024) {
                    launch.template operator()<1024, 512, 1, 8192, 4096, 3>();
                } else {
                    launch.template operator()<4096, 256, 1, 4096, 4096, 3>();
                }
            };
            if (sorted_value) {
                dispatch.template operator()<true, false, true>();
            } else {
                BOOL_SWITCH(sorted_index, SORTED_INDEX, [&]() {
                    BOOL_SWITCH(return_value, RETURN_VALUE, [&]() {
                        dispatch.template operator()<false, SORTED_INDEX, RETURN_VALUE>();
                    });
                });
            }
        });
    }
#else
    TORCH_CHECK(value_t == at::kBFloat16 || value_t == at::kFloat,
                "input dtype must be bfloat16 or float32 on Ascend");
    TORCH_CHECK((uint32_t)vocab_size < MAX_VOCAB_SIZE, "vocab_size must be < 2M on Ascend");

#if defined(DEEP_SELECT_ASCEND_C220)
    if (value_t == at::kFloat) {
        TORCH_CHECK(output_index_t == at::kInt || output_index_t == at::kLong,
                    "output_idx dtype must be torch.int32 or torch.int64 for float32 on Ascend");
        deepselect_c220_launch_fp32(
            args.batch_size,
            args.vocab_size,
            args.topk,
            args.input,
            args.output_value,
            args.output_index,
            args.end_ptr,
            args.output_idx_offset,
            args.stride_input_batch,
            args.stride_output_value_batch,
            args.stride_output_index_batch,
            args.sorted_value ? 1u : 0u,
            args.sorted_index ? 1u : 0u,
            args.return_value ? 1u : 0u,
            output_index_t == at::kLong ? 1u : 0u,
            args.idx_oob_fill_value,
            args.value_oob_fill_value,
            args.abort_when_nan_found ? 1u : 0u,
            args.stream);
    } else {
        TORCH_CHECK(output_index_t == at::kInt,
                    "output_idx dtype must be torch.int32 for bfloat16 on Ascend");
        TORCH_CHECK(!sorted_value, "sorting by value is only supported for float32 on Ascend");
        deepselect_c220_launch_bf16(
            args.batch_size,
            args.vocab_size,
            args.topk,
            args.input,
            args.output_value,
            args.output_index,
            args.end_ptr,
            args.output_idx_offset,
            args.stride_input_batch,
            args.stride_output_value_batch,
            args.stride_output_index_batch,
            args.sorted_index ? 1u : 0u,
            args.return_value ? 1u : 0u,
            args.idx_oob_fill_value,
            args.value_oob_fill_bits,
            args.abort_when_nan_found ? 1u : 0u,
            args.stream);
    }
#else
    if (value_t == at::kFloat) {
        // The fp32 kernel covers all three sort modes (none, by index, by value) and both output
        // index types.
        TORCH_CHECK(output_index_t == at::kInt || output_index_t == at::kLong,
                    "output_idx dtype must be torch.int32 or torch.int64 for float32 on Ascend");
        using topk_select_ascend_fp32::Config;
        using topk_select_ascend_fp32::run_topk_select_kernel;
        BOOL_SWITCH(output_index_t == at::kLong, OUT_IDX_INT64, [&]() {
            const auto launch = [&]<bool kSortedIndex, bool kSortedValue>() {
                if (topk <= 512) {
                    run_topk_select_kernel<
                        Config{512, kSortedIndex, kSortedValue, OUT_IDX_INT64}>(args);
                } else if (topk <= 1024) {
                    run_topk_select_kernel<
                        Config{1024, kSortedIndex, kSortedValue, OUT_IDX_INT64}>(args);
                } else {
                    run_topk_select_kernel<
                        Config{4096, kSortedIndex, kSortedValue, OUT_IDX_INT64}>(args);
                }
            };
            if (sorted_value) {
                launch.template operator()<false, true>();
            } else if (sorted_index) {
                launch.template operator()<true, false>();
            } else {
                launch.template operator()<false, false>();
            }
        });
    } else {
        TORCH_CHECK(output_index_t == at::kInt,
                    "output_idx dtype must be torch.int32 for bfloat16 on Ascend");
        TORCH_CHECK(!sorted_value, "sorting by value is only supported for float32 on Ascend");

        BOOL_SWITCH(sorted_index, SORTED_INDEX, [&]() {
            using topk_select_ascend::Config;
            using topk_select_ascend::run_topk_select_kernel;
            if (topk <= 512) {
                run_topk_select_kernel<Config{512, SORTED_INDEX}>(args);
            } else if (topk <= 1024) {
                run_topk_select_kernel<Config{1024, SORTED_INDEX}>(args);
            } else {
                run_topk_select_kernel<Config{4096, SORTED_INDEX}>(args);
            }
        });
    }
#endif
#endif
}

std::pair<uint32_t, uint32_t> get_alignment_requirement() {
    return {INPUT_STRIDE_ALIGNMENT_REQUIREMENT, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("topk", &topk);
    m.def("get_alignment_requirement", &get_alignment_requirement);
}
