cmake_minimum_required(VERSION 3.16)
project(deepselect_c220 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(SOC_VERSION "Ascend910_9362" CACHE STRING "Target Ascend 910B/910C SoC (e.g. Ascend910_9362, Ascend910B3)")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit root")
if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
endif()

set(ASCEND_CMAKE_DIR "")
if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCEND_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCEND_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
else()
    message(FATAL_ERROR "CANN ascendc.cmake not found under ${ASCEND_CANN_PACKAGE_PATH}")
endif()

set(ASCEND_HOME_PATH "${ASCEND_CANN_PACKAGE_PATH}")
set(RUN_MODE "npu" CACHE STRING "Ascend C run mode")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_ASC_STANDARD 17)

include("${ASCEND_CMAKE_DIR}/ascendc.cmake")

# Propagate include paths into CANN 9.0.0 ascendc.cmake precompile/preprocess subprojects.
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
)

# Ascend 910B/910C (dav-c220, 192 KiB MemBased UB) pure AIV TopK kernels:
# strictly ONE __global__ entry per TU to guarantee zero COMDAT symbol collisions.
ascendc_library(deepselect_c220_kernels SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/topk_c220_bf16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/topk_c220_fp32.cpp
)
if(COMMAND ascendc_include_directories)
    ascendc_include_directories(deepselect_c220_kernels PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../..
    )
endif()
target_include_directories(deepselect_c220_kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
)
set(DEEPSELECT_C220_PAGE_SIZE "4096" CACHE STRING "dav-c220 DMA page size (elems)")
set(DEEPSELECT_C220_CAND_CAP "8192" CACHE STRING "dav-c220 UB candidate capacity (elems)")
set(DEEPSELECT_C220_WARMUP_PAGES "2" CACHE STRING "dav-c220 randomized warmup pages")

if(COMMAND ascendc_compile_options)
    ascendc_compile_options(deepselect_c220_kernels PRIVATE
        --cce-auto-sync=off
        -DDEEPSELECT_C220_PAGE_SIZE=${DEEPSELECT_C220_PAGE_SIZE}u
        -DDEEPSELECT_C220_CAND_CAP=${DEEPSELECT_C220_CAND_CAP}u
        -DDEEPSELECT_C220_WARMUP_PAGES=${DEEPSELECT_C220_WARMUP_PAGES}u
    )
else()
    target_compile_options(deepselect_c220_kernels PRIVATE
        --cce-auto-sync=off
        -DDEEPSELECT_C220_PAGE_SIZE=${DEEPSELECT_C220_PAGE_SIZE}u
        -DDEEPSELECT_C220_CAND_CAP=${DEEPSELECT_C220_CAND_CAP}u
        -DDEEPSELECT_C220_WARMUP_PAGES=${DEEPSELECT_C220_WARMUP_PAGES}u
    )
endif()
target_link_libraries(deepselect_c220_kernels PRIVATE ${CMAKE_DL_LIBS})
