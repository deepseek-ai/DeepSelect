#pragma once

#include <cstdint>

#include "structs.h"
#include "rocm_kernels/config.h"

namespace topk_select_rocm {

template <Config CONFIG>
void run_topk_select_kernel(const TopkSelectArgs& args);

void launch_topk_rocm_dispatch(const TopkSelectArgs& args, bool is_fp32, bool out_idx_i64);

}  // namespace topk_select_rocm
