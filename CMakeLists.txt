cmake_minimum_required(VERSION 3.18)
project(sybila_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================================
# ROCm / HIP Multi-Rack Toolchain
# Supports MI250 (gfx90a), MI300X (gfx942), MI350X (gfx950), RDNA3/4 (gfx11/12).
#
# Usage:
#   cmake -B build -G Ninja                                    # auto-detect via rocminfo
#   cmake -B build -G Ninja -DSYBILA_GPU_ARCHS="gfx90a;gfx942" # fat multi-rack binary
#   cmake -B build -G Ninja -DSYBILA_GPU_ARCHS=gfx950          # single target rack
#
# IRON COMPILER RULES:
#   NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero, NEVER :xnack-!
# ============================================================================
set(ROCM_PATH "/opt/rocm" CACHE PATH "Path to ROCm installation")
set(GPU_ARCH "" CACHE STRING "Legacy single-arch override (prefer SYBILA_GPU_ARCHS)")
set(SYBILA_GPU_ARCHS "native" CACHE STRING "Target AMDGPU archs ('native' or semicolon-separated list)")
option(SYBILA_BUILD_HSACO "Auto-build AMDGCN .hsaco microkernels via asm_gen" ON)

find_program(HIPCC_EXECUTABLE
    NAMES hipcc
    HINTS "${ROCM_PATH}/bin" ENV ROCM_PATH
    PATH_SUFFIXES bin
)

find_program(ROCMINFO_EXECUTABLE
    NAMES rocminfo
    HINTS "${ROCM_PATH}/bin" ENV ROCM_PATH
    PATH_SUFFIXES bin
)

find_program(AMDGCN_CLANG_EXECUTABLE
    NAMES clang++
    HINTS "${ROCM_PATH}/llvm/bin" "${ROCM_PATH}/lib/llvm/bin"
    NO_DEFAULT_PATH
)
find_program(AMDGCN_LLD_EXECUTABLE
    NAMES ld.lld
    HINTS "${ROCM_PATH}/llvm/bin" "${ROCM_PATH}/lib/llvm/bin"
    NO_DEFAULT_PATH
)

# Optional dev-only Python (NEVER required for building sybila_core or .hsaco!)
find_package(Python3 COMPONENTS Interpreter QUIET)

set(ROCM_INCLUDE_DIR "${ROCM_PATH}/include")
set(ROCM_LIB_DIR "${ROCM_PATH}/lib")

# Resolve SYBILA_GPU_ARCHS -> SYBILA_RESOLVED_GPU_ARCHS
if(NOT GPU_ARCH STREQUAL "")
    set(SYBILA_RESOLVED_GPU_ARCHS "${GPU_ARCH}")
elseif(SYBILA_GPU_ARCHS STREQUAL "native")
    set(_detected_archs "")
    if(ROCMINFO_EXECUTABLE)
        execute_process(
            COMMAND "${ROCMINFO_EXECUTABLE}"
            OUTPUT_VARIABLE _rocminfo_out
            ERROR_QUIET
            RESULT_VARIABLE _rocminfo_rc
            TIMEOUT 10
        )
        if(_rocminfo_rc EQUAL 0)
            string(REGEX MATCHALL "Name:[ \t]+gfx[0-9a-z]+" _arch_matches "${_rocminfo_out}")
            foreach(_m IN LISTS _arch_matches)
                string(REGEX REPLACE "^Name:[ \t]+" "" _a "${_m}")
                if(NOT _a STREQUAL "")
                    list(APPEND _detected_archs "${_a}")
                endif()
            endforeach()
            list(REMOVE_DUPLICATES _detected_archs)
        endif()
    endif()
    if(_detected_archs)
        set(SYBILA_RESOLVED_GPU_ARCHS "${_detected_archs}")
    else()
        set(SYBILA_RESOLVED_GPU_ARCHS "gfx90a")
    endif()
else()
    set(SYBILA_RESOLVED_GPU_ARCHS "${SYBILA_GPU_ARCHS}")
endif()

# Enforce iron rule: strip any accidental :xnack- qualifier
set(_clean_archs "")
foreach(_a IN LISTS SYBILA_RESOLVED_GPU_ARCHS)
    string(REGEX REPLACE ":.*$" "" _base "${_a}")
    if(NOT _base STREQUAL "")
        list(APPEND _clean_archs "${_base}")
    endif()
endforeach()
list(REMOVE_DUPLICATES _clean_archs)
set(SYBILA_RESOLVED_GPU_ARCHS "${_clean_archs}")

set(SYBILA_ALL_ARCH_FLAGS "")
set(SYBILA_HAS_ARCH_CDNA   FALSE)
set(SYBILA_HAS_ARCH_GFX90A FALSE)
set(SYBILA_HAS_ARCH_GFX942 FALSE)
set(SYBILA_HAS_ARCH_GFX950 FALSE)
set(SYBILA_HAS_ARCH_RDNA   FALSE)
set(SYBILA_CDNA_ARCHS      "")
set(SYBILA_RDNA_ARCHS      "")

foreach(_a IN LISTS SYBILA_RESOLVED_GPU_ARCHS)
    list(APPEND SYBILA_ALL_ARCH_FLAGS "--offload-arch=${_a}")
    if(_a STREQUAL "gfx90a")
        set(SYBILA_HAS_ARCH_GFX90A TRUE)
        set(SYBILA_HAS_ARCH_CDNA   TRUE)
        list(APPEND SYBILA_CDNA_ARCHS "${_a}")
    elseif(_a MATCHES "^gfx94[012]$")
        set(SYBILA_HAS_ARCH_GFX942 TRUE)
        set(SYBILA_HAS_ARCH_CDNA   TRUE)
        list(APPEND SYBILA_CDNA_ARCHS "${_a}")
    elseif(_a STREQUAL "gfx950")
        set(SYBILA_HAS_ARCH_GFX950 TRUE)
        set(SYBILA_HAS_ARCH_CDNA   TRUE)
        list(APPEND SYBILA_CDNA_ARCHS "${_a}")
    elseif(_a MATCHES "^gfx9[5-9][0-9a-z]+$")
        set(SYBILA_HAS_ARCH_CDNA   TRUE)
        list(APPEND SYBILA_CDNA_ARCHS "${_a}")
    elseif(_a MATCHES "^gfx1[12][0-9a-z]*$")
        set(SYBILA_HAS_ARCH_RDNA TRUE)
        list(APPEND SYBILA_RDNA_ARCHS "${_a}")
    endif()
endforeach()

set(SYBILA_ARCH_DEFINES "")
if(SYBILA_HAS_ARCH_CDNA)
    list(APPEND SYBILA_ARCH_DEFINES "-DSYBILA_ENABLE_ARCH_CDNA=1")
endif()
if(SYBILA_HAS_ARCH_GFX90A)
    list(APPEND SYBILA_ARCH_DEFINES "-DSYBILA_ENABLE_ARCH_GFX90A=1")
endif()
if(SYBILA_HAS_ARCH_GFX942)
    list(APPEND SYBILA_ARCH_DEFINES "-DSYBILA_ENABLE_ARCH_GFX942=1")
endif()
if(SYBILA_HAS_ARCH_GFX950)
    list(APPEND SYBILA_ARCH_DEFINES "-DSYBILA_ENABLE_ARCH_GFX950=1")
endif()
if(SYBILA_HAS_ARCH_RDNA)
    list(APPEND SYBILA_ARCH_DEFINES "-DSYBILA_ENABLE_ARCH_RDNA=1")
endif()

message(STATUS "[sybila_core] Target GPU architectures : ${SYBILA_RESOLVED_GPU_ARCHS}")
message(STATUS "[sybila_core] Arch backend tiers       : cdna=${SYBILA_HAS_ARCH_CDNA} (${SYBILA_CDNA_ARCHS}) gfx90a=${SYBILA_HAS_ARCH_GFX90A} gfx942=${SYBILA_HAS_ARCH_GFX942} gfx950=${SYBILA_HAS_ARCH_GFX950} rdna=${SYBILA_HAS_ARCH_RDNA}")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

find_package(Threads REQUIRED)

set(SYBILA_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/types.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/config.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/ops.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/runtime.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/kv_cache.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/model_if.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/engine.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/lora.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/spec_grammar.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/mixed_batch.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/generic_transformer.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/dsv41_ep_dedup.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sybila/dp_ep.hpp
)

set(SYBILA_KERNEL_CORE_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/api/arch_detect.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/api/kernel_ops.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/core/arch_traits.cuh
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/core/math_safe.cuh
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/core/quant_codecs.cuh
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/core/xgmi_protocol.cuh
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/core/cdna_intrinsics.cuh
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/core/dispatch_utils.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/core/detail/sampling_mtp_impl.cuh
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/runtime/hsaco_loader.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx90a/hip/gfx90a_hsaco_cache.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/cdna/hip/xgmi_rsag_pipelined.cuh
)

# ============================================================================
# Target 1: libsybila_kernels.so (Multi-Rack Fat HIP + OpTable Runtime Dispatch)
# CRITICAL INIT-ORDER RULE (Audit D2/Q7):
#   src/kernels/core/early_rocm_env.hip MUST be linked FIRST so constructor(101)
#   lands at .init_array[0] BEFORE any __hip_module_ctor inside libsybila_kernels.so!
# ============================================================================
set(SYBILA_EARLY_ENV_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/core/early_rocm_env.hip")

set(SYBILA_GENERIC_HIP_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/comm/xgmi_p2p.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/comm/xgmi_alltoall.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/gemm/gemm_bf16.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/gemm/gemm_mxfp8.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/moe/moe_mxfp4.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/moe/moe_fp8.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/moe/dsv41_ep_dedup.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/memory/norm_residual.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/memory/ple.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/memory/engram.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/sampling/sampling_mtp.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/attn/gdp.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/attn/dsa.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/attn/gdn.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/attn/qsa.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/attn/mla.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/attn/standard_gqa.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/lora/lora_ops.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/vision/vision_kernels.hip
)

file(GLOB SYBILA_CDNA_HIP_SRCS   CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/cdna/hip/*.hip")
file(GLOB SYBILA_GFX90A_HIP_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx90a/hip/*.hip")
file(GLOB SYBILA_GFX942_HIP_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx942/hip/*.hip")
file(GLOB SYBILA_GFX950_HIP_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx950/hip/*.hip")
file(GLOB SYBILA_RDNA_HIP_SRCS   CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/rdna/hip/*.hip")
list(SORT SYBILA_CDNA_HIP_SRCS)
list(SORT SYBILA_GFX90A_HIP_SRCS)
list(SORT SYBILA_GFX942_HIP_SRCS)
list(SORT SYBILA_GFX950_HIP_SRCS)
list(SORT SYBILA_RDNA_HIP_SRCS)

set(SYBILA_KERNEL_API_CPP_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/api/arch_detect.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/api/ops_dispatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/runtime/hsaco_loader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/register_generic.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/cdna/register_cdna.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx90a/register_gfx90a.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx942/register_gfx942.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx950/register_gfx950.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/rdna/register_rdna.cpp
)

set(SYBILA_KERNELS_SO "${CMAKE_BINARY_DIR}/libsybila_kernels.so")
set(SYBILA_HAS_KERNELS FALSE)

set(_generic_present TRUE)
foreach(_gsrc IN LISTS SYBILA_GENERIC_HIP_SRCS)
    if(NOT EXISTS "${_gsrc}")
        set(_generic_present FALSE)
        message(STATUS "[sybila_core] Pending generic HIP TU: ${_gsrc}")
    endif()
endforeach()

if(HIPCC_EXECUTABLE AND EXISTS "${SYBILA_EARLY_ENV_SRC}" AND _generic_present)
    set(SYBILA_HAS_KERNELS TRUE)
    set(SYBILA_HIP_OBJ_DIR "${CMAKE_BINARY_DIR}/hip_objs")
    file(MAKE_DIRECTORY "${SYBILA_HIP_OBJ_DIR}")

    set(SYBILA_COMMON_HIP_FLAGS
        -O3
        -std=c++20
        -fPIC
        -fno-fast-math
        -D__HIP_PLATFORM_AMD__
        ${SYBILA_ARCH_DEFINES}
        -I${CMAKE_CURRENT_SOURCE_DIR}/include
        -I${CMAKE_CURRENT_SOURCE_DIR}/src
        -I${ROCM_INCLUDE_DIR}
    )

    # Multi-arch builds (>1 GPU arch) package arch-subset tiers (cdna, gfx90a,
    # gfx942, gfx950, rdna) into sibling dlopen plugins (libsybila_arch_*.so)
    # loaded strictly for the detected GPU ISA. This keeps HIP_ENABLE_DEFERRED_LOADING=0
    # (zero ROCm CLR lazy-load stalls/races) and avoids loading non-matching ISA fatbins!
    # Single-arch builds link everything directly into one libsybila_kernels.so.
    list(LENGTH SYBILA_GPU_ARCHS _sybila_n_archs)
    set(SYBILA_USE_ARCH_PLUGINS FALSE)
    if(_sybila_n_archs GREATER 1)
        set(SYBILA_USE_ARCH_PLUGINS TRUE)
    endif()

    set(SYBILA_CORE_KERNEL_OBJECTS "")
    set(SYBILA_CDNA_PLUGIN_OBJECTS "")
    set(SYBILA_GFX90A_PLUGIN_OBJECTS "")
    set(SYBILA_GFX942_PLUGIN_OBJECTS "")
    set(SYBILA_GFX950_PLUGIN_OBJECTS "")
    set(SYBILA_RDNA_PLUGIN_OBJECTS "")

    # Helper macro to add a per-TU HIP compile rule into a target object list
    macro(sybila_add_hip_obj_to _out_list _src _arch_flags _extra_flags _label)
        file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}/src" "${_src}")
        string(REPLACE "/" "_" _stem "${_rel}")
        set(_obj "${SYBILA_HIP_OBJ_DIR}/${_stem}.o")
        add_custom_command(
            OUTPUT "${_obj}"
            COMMAND "${HIPCC_EXECUTABLE}" ${_arch_flags} ${SYBILA_COMMON_HIP_FLAGS} ${_extra_flags} -c "${_src}" -o "${_obj}"
            DEPENDS "${_src}" ${SYBILA_PUBLIC_HEADERS} ${SYBILA_KERNEL_CORE_HEADERS}
            COMMENT "Compiling ${_label} HIP object ${_rel}"
            VERBATIM
        )
        list(APPEND ${_out_list} "${_obj}")
    endmacro()

    # 1. MUST BE FIRST (.init_array[0]):
    sybila_add_hip_obj_to(SYBILA_CORE_KERNEL_OBJECTS "${SYBILA_EARLY_ENV_SRC}" "${SYBILA_ALL_ARCH_FLAGS}" "" "core")

    # 2. Portable generic/ baseline (compiled for ALL target archs):
    foreach(_gsrc IN LISTS SYBILA_GENERIC_HIP_SRCS)
        sybila_add_hip_obj_to(SYBILA_CORE_KERNEL_OBJECTS "${_gsrc}" "${SYBILA_ALL_ARCH_FLAGS}" "" "generic")
    endforeach()

    # 3. Tier-1 proto-CDNA Wave64+MFMA baseline (compiled for ALL CDNA2+ archs: gfx90a/942/950/96x):
    if(SYBILA_HAS_ARCH_CDNA AND SYBILA_CDNA_ARCHS)
        set(_cdna_flags "")
        foreach(_ca IN LISTS SYBILA_CDNA_ARCHS)
            list(APPEND _cdna_flags "--offload-arch=${_ca}")
        endforeach()
        foreach(_csrc IN LISTS SYBILA_CDNA_HIP_SRCS)
            sybila_add_hip_obj_to(SYBILA_CDNA_PLUGIN_OBJECTS "${_csrc}" "${_cdna_flags}" "-mllvm;--amdgpu-kernarg-preload-count=16" "cdna")
        endforeach()
    endif()

    # 4. Tier-2 chip-specific overrides (each compiled ONLY for its matching ISA!):
    if(SYBILA_HAS_ARCH_GFX90A)
        foreach(_asrc IN LISTS SYBILA_GFX90A_HIP_SRCS)
            sybila_add_hip_obj_to(SYBILA_GFX90A_PLUGIN_OBJECTS "${_asrc}" "--offload-arch=gfx90a" "-mllvm;--amdgpu-kernarg-preload-count=16" "gfx90a")
        endforeach()
    endif()
    if(SYBILA_HAS_ARCH_GFX942)
        foreach(_asrc IN LISTS SYBILA_GFX942_HIP_SRCS)
            sybila_add_hip_obj_to(SYBILA_GFX942_PLUGIN_OBJECTS "${_asrc}" "--offload-arch=gfx942" "-mllvm;--amdgpu-kernarg-preload-count=16" "gfx942")
        endforeach()
    endif()
    if(SYBILA_HAS_ARCH_GFX950)
        foreach(_asrc IN LISTS SYBILA_GFX950_HIP_SRCS)
            sybila_add_hip_obj_to(SYBILA_GFX950_PLUGIN_OBJECTS "${_asrc}" "--offload-arch=gfx950" "-mllvm;--amdgpu-kernarg-preload-count=16" "gfx950")
        endforeach()
    endif()
    if(SYBILA_HAS_ARCH_RDNA AND SYBILA_RDNA_ARCHS)
        set(_rdna_flags "")
        foreach(_ra IN LISTS SYBILA_RDNA_ARCHS)
            list(APPEND _rdna_flags "--offload-arch=${_ra}")
        endforeach()
        foreach(_asrc IN LISTS SYBILA_RDNA_HIP_SRCS)
            sybila_add_hip_obj_to(SYBILA_RDNA_PLUGIN_OBJECTS "${_asrc}" "${_rdna_flags}" "" "rdna")
        endforeach()
    endif()

    # 5. Host OpTable dispatch & backend registration C++20 TUs:
    set(_sybila_plugin_def "")
    if(SYBILA_USE_ARCH_PLUGINS)
        set(_sybila_plugin_def "-DSYBILA_USE_ARCH_PLUGINS=1")
    endif()

    macro(sybila_add_api_cpp_obj _out_list _csrc)
        file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}/src" "${_csrc}")
        string(REPLACE "/" "_" _stem "${_rel}")
        set(_obj "${SYBILA_HIP_OBJ_DIR}/${_stem}.o")
        add_custom_command(
            OUTPUT "${_obj}"
            COMMAND "${HIPCC_EXECUTABLE}" -x c++ -O3 -std=c++20 -fPIC -Wall -Wextra -Wno-unused-parameter -fno-fast-math
                    -D__HIP_PLATFORM_AMD__ ${SYBILA_ARCH_DEFINES} ${_sybila_plugin_def}
                    -I${CMAKE_CURRENT_SOURCE_DIR}/include
                    -I${CMAKE_CURRENT_SOURCE_DIR}/src
                    -I${ROCM_INCLUDE_DIR}
                    -c "${_csrc}" -o "${_obj}"
            DEPENDS "${_csrc}" ${SYBILA_PUBLIC_HEADERS} ${SYBILA_KERNEL_CORE_HEADERS}
            COMMENT "Compiling kernel API object ${_rel}"
            VERBATIM
        )
        list(APPEND ${_out_list} "${_obj}")
    endmacro()

    set(SYBILA_ARCH_PLUGIN_SOS "")
    if(NOT SYBILA_USE_ARCH_PLUGINS)
        # Single-arch build: link everything into one libsybila_kernels.so
        foreach(_csrc IN LISTS SYBILA_KERNEL_API_CPP_SRCS)
            sybila_add_api_cpp_obj(SYBILA_CORE_KERNEL_OBJECTS "${_csrc}")
        endforeach()
        set(SYBILA_ALL_KERNEL_OBJECTS
            ${SYBILA_CORE_KERNEL_OBJECTS}
            ${SYBILA_CDNA_PLUGIN_OBJECTS}
            ${SYBILA_GFX90A_PLUGIN_OBJECTS}
            ${SYBILA_GFX942_PLUGIN_OBJECTS}
            ${SYBILA_GFX950_PLUGIN_OBJECTS}
            ${SYBILA_RDNA_PLUGIN_OBJECTS}
        )
        add_custom_command(
            OUTPUT "${SYBILA_KERNELS_SO}"
            COMMAND "${HIPCC_EXECUTABLE}"
                ${SYBILA_ALL_ARCH_FLAGS}
                -O3
                -shared
                -fPIC
                -Wl,-soname,libsybila_kernels.so
                -Wl,-rpath,${ROCM_LIB_DIR}
                ${SYBILA_ALL_KERNEL_OBJECTS}
                -o "${SYBILA_KERNELS_SO}"
            DEPENDS ${SYBILA_ALL_KERNEL_OBJECTS}
            COMMENT "Linking multi-rack libsybila_kernels.so (${SYBILA_RESOLVED_GPU_ARCHS})"
            VERBATIM
        )
    else()
        # Multi-arch build: core libsybila_kernels.so (all archs) + per-tier dlopen plugins
        foreach(_csrc
            "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/api/arch_detect.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/api/ops_dispatch.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/runtime/hsaco_loader.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/generic/register_generic.cpp"
        )
            sybila_add_api_cpp_obj(SYBILA_CORE_KERNEL_OBJECTS "${_csrc}")
        endforeach()

        add_custom_command(
            OUTPUT "${SYBILA_KERNELS_SO}"
            COMMAND "${HIPCC_EXECUTABLE}"
                ${SYBILA_ALL_ARCH_FLAGS}
                -O3
                -shared
                -fPIC
                -Wl,-soname,libsybila_kernels.so
                -Wl,-rpath,${ROCM_LIB_DIR}
                ${SYBILA_CORE_KERNEL_OBJECTS}
                -ldl
                -o "${SYBILA_KERNELS_SO}"
            DEPENDS ${SYBILA_CORE_KERNEL_OBJECTS}
            COMMENT "Linking multi-arch core libsybila_kernels.so (${SYBILA_RESOLVED_GPU_ARCHS})"
            VERBATIM
        )

        set(SYBILA_ARCH_CDNA_SO "${CMAKE_BINARY_DIR}/libsybila_arch_cdna.so")
        if(SYBILA_HAS_ARCH_CDNA AND SYBILA_CDNA_ARCHS)
            sybila_add_api_cpp_obj(SYBILA_CDNA_PLUGIN_OBJECTS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/cdna/register_cdna.cpp")
            add_custom_command(
                OUTPUT "${SYBILA_ARCH_CDNA_SO}"
                COMMAND "${HIPCC_EXECUTABLE}"
                    ${_cdna_flags}
                    -O3 -shared -fPIC
                    -Wl,-soname,libsybila_arch_cdna.so
                    "-Wl,-rpath,$ORIGIN:${ROCM_LIB_DIR}"
                    ${SYBILA_CDNA_PLUGIN_OBJECTS}
                    "${SYBILA_KERNELS_SO}"
                    -o "${SYBILA_ARCH_CDNA_SO}"
                DEPENDS ${SYBILA_CDNA_PLUGIN_OBJECTS} "${SYBILA_KERNELS_SO}"
                COMMENT "Linking Tier-1 plugin libsybila_arch_cdna.so"
                VERBATIM
            )
            list(APPEND SYBILA_ARCH_PLUGIN_SOS "${SYBILA_ARCH_CDNA_SO}")
        endif()

        if(SYBILA_HAS_ARCH_GFX90A)
            set(_so "${CMAKE_BINARY_DIR}/libsybila_arch_gfx90a.so")
            sybila_add_api_cpp_obj(SYBILA_GFX90A_PLUGIN_OBJECTS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx90a/register_gfx90a.cpp")
            add_custom_command(
                OUTPUT "${_so}"
                COMMAND "${HIPCC_EXECUTABLE}"
                    --offload-arch=gfx90a
                    -O3 -shared -fPIC
                    -Wl,-soname,libsybila_arch_gfx90a.so
                    "-Wl,-rpath,$ORIGIN:${ROCM_LIB_DIR}"
                    ${SYBILA_GFX90A_PLUGIN_OBJECTS}
                    "${SYBILA_ARCH_CDNA_SO}" "${SYBILA_KERNELS_SO}"
                    -o "${_so}"
                DEPENDS ${SYBILA_GFX90A_PLUGIN_OBJECTS} "${SYBILA_ARCH_CDNA_SO}" "${SYBILA_KERNELS_SO}"
                COMMENT "Linking Tier-2 plugin libsybila_arch_gfx90a.so"
                VERBATIM
            )
            list(APPEND SYBILA_ARCH_PLUGIN_SOS "${_so}")
        endif()

        if(SYBILA_HAS_ARCH_GFX942)
            set(_so "${CMAKE_BINARY_DIR}/libsybila_arch_gfx942.so")
            sybila_add_api_cpp_obj(SYBILA_GFX942_PLUGIN_OBJECTS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx942/register_gfx942.cpp")
            add_custom_command(
                OUTPUT "${_so}"
                COMMAND "${HIPCC_EXECUTABLE}"
                    --offload-arch=gfx942
                    -O3 -shared -fPIC
                    -Wl,-soname,libsybila_arch_gfx942.so
                    "-Wl,-rpath,$ORIGIN:${ROCM_LIB_DIR}"
                    ${SYBILA_GFX942_PLUGIN_OBJECTS}
                    "${SYBILA_ARCH_CDNA_SO}" "${SYBILA_KERNELS_SO}"
                    -o "${_so}"
                DEPENDS ${SYBILA_GFX942_PLUGIN_OBJECTS} "${SYBILA_ARCH_CDNA_SO}" "${SYBILA_KERNELS_SO}"
                COMMENT "Linking Tier-2 plugin libsybila_arch_gfx942.so"
                VERBATIM
            )
            list(APPEND SYBILA_ARCH_PLUGIN_SOS "${_so}")
        endif()

        if(SYBILA_HAS_ARCH_GFX950)
            set(_so "${CMAKE_BINARY_DIR}/libsybila_arch_gfx950.so")
            sybila_add_api_cpp_obj(SYBILA_GFX950_PLUGIN_OBJECTS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx950/register_gfx950.cpp")
            add_custom_command(
                OUTPUT "${_so}"
                COMMAND "${HIPCC_EXECUTABLE}"
                    --offload-arch=gfx950
                    -O3 -shared -fPIC
                    -Wl,-soname,libsybila_arch_gfx950.so
                    "-Wl,-rpath,$ORIGIN:${ROCM_LIB_DIR}"
                    ${SYBILA_GFX950_PLUGIN_OBJECTS}
                    "${SYBILA_ARCH_CDNA_SO}" "${SYBILA_KERNELS_SO}"
                    -o "${_so}"
                DEPENDS ${SYBILA_GFX950_PLUGIN_OBJECTS} "${SYBILA_ARCH_CDNA_SO}" "${SYBILA_KERNELS_SO}"
                COMMENT "Linking Tier-2 plugin libsybila_arch_gfx950.so"
                VERBATIM
            )
            list(APPEND SYBILA_ARCH_PLUGIN_SOS "${_so}")
        endif()

        if(SYBILA_HAS_ARCH_RDNA AND SYBILA_RDNA_ARCHS)
            set(_so "${CMAKE_BINARY_DIR}/libsybila_arch_rdna.so")
            sybila_add_api_cpp_obj(SYBILA_RDNA_PLUGIN_OBJECTS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/rdna/register_rdna.cpp")
            add_custom_command(
                OUTPUT "${_so}"
                COMMAND "${HIPCC_EXECUTABLE}"
                    ${_rdna_flags}
                    -O3 -shared -fPIC
                    -Wl,-soname,libsybila_arch_rdna.so
                    "-Wl,-rpath,$ORIGIN:${ROCM_LIB_DIR}"
                    ${SYBILA_RDNA_PLUGIN_OBJECTS}
                    "${SYBILA_KERNELS_SO}"
                    -o "${_so}"
                DEPENDS ${SYBILA_RDNA_PLUGIN_OBJECTS} "${SYBILA_KERNELS_SO}"
                COMMENT "Linking Tier-2 plugin libsybila_arch_rdna.so"
                VERBATIM
            )
            list(APPEND SYBILA_ARCH_PLUGIN_SOS "${_so}")
        endif()
    endif()

    add_custom_target(sybila_kernels_target ALL DEPENDS "${SYBILA_KERNELS_SO}" ${SYBILA_ARCH_PLUGIN_SOS})
endif()

# ============================================================================
# Target 1b: Self-Contained Per-Arch AMDGCN .s -> .hsaco Build (0% Python!)
# Assembles checked-in src/kernels/arch/<arch>/asm/*.s directly via clang++ +
# ld.lld in parallel Ninja rules -> build/hsaco/<arch>/*.hsaco!
# Dev-only Python generators live in src/kernels/arch/<arch>/asm_gen/ and are
# exposed as manual opt-in targets (regen_asm_<arch>), NEVER invoked by `ALL`.
# ============================================================================
function(sybila_add_arch_asm_hsacos ARCH_DIR MCPU)
    file(GLOB _asm_srcs CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/${ARCH_DIR}/asm/*.s"
    )
    list(SORT _asm_srcs)
    if(NOT _asm_srcs)
        return()
    endif()
    if(NOT AMDGCN_CLANG_EXECUTABLE OR NOT AMDGCN_LLD_EXECUTABLE)
        message(WARNING "[sybila_core] Skipping ${ARCH_DIR} .hsaco assembly: clang++/ld.lld not found under ${ROCM_PATH}/llvm/bin")
        return()
    endif()

    set(_out_dir "${CMAKE_BINARY_DIR}/hsaco/${ARCH_DIR}")
    file(MAKE_DIRECTORY "${_out_dir}")
    set(_hsaco_outputs "")
    foreach(_s IN LISTS _asm_srcs)
        get_filename_component(_stem "${_s}" NAME_WE)
        set(_obj   "${_out_dir}/${_stem}.o")
        set(_hsaco "${_out_dir}/${_stem}.hsaco")
        add_custom_command(
            OUTPUT "${_hsaco}"
            COMMAND "${AMDGCN_CLANG_EXECUTABLE}" -x assembler -target amdgcn-amd-amdhsa
                    "-mcpu=${MCPU}" -c "${_s}" -o "${_obj}"
            COMMAND "${AMDGCN_LLD_EXECUTABLE}" -shared "${_obj}" -o "${_hsaco}"
            COMMAND "${CMAKE_COMMAND}" -E rm -f "${_obj}"
            DEPENDS "${_s}"
            COMMENT "Assembling ${ARCH_DIR} AMDGCN ${_stem}.hsaco"
            VERBATIM
        )
        list(APPEND _hsaco_outputs "${_hsaco}")
    endforeach()
    list(LENGTH _hsaco_outputs _cnt)
    message(STATUS "[sybila_core] AMDGCN .s -> .hsaco (${ARCH_DIR}): ${_cnt} kernels (0% Python)")
    add_custom_target("sybila_hsaco_${ARCH_DIR}" ALL DEPENDS ${_hsaco_outputs})
endfunction()

if(SYBILA_BUILD_HSACO)
    if(SYBILA_HAS_ARCH_GFX90A)
        sybila_add_arch_asm_hsacos("gfx90a" "gfx90a")
    endif()
    if(SYBILA_HAS_ARCH_GFX942)
        sybila_add_arch_asm_hsacos("gfx942" "gfx942")
    endif()
    if(SYBILA_HAS_ARCH_GFX950)
        sybila_add_arch_asm_hsacos("gfx950" "gfx950")
    endif()
    if(SYBILA_HAS_ARCH_RDNA AND SYBILA_RDNA_ARCHS)
        list(GET SYBILA_RDNA_ARCHS 0 _rdna_mcpu)
        sybila_add_arch_asm_hsacos("rdna" "${_rdna_mcpu}")
    endif()
endif()

# Optional dev-only manual targets to regenerate/verify gfx90a asm/*.s from asm_gen/*.py
if(Python3_Interpreter_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx90a/asm_gen/build_mono_hsacos.py")
    add_custom_target(regen_asm_gfx90a
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx90a/asm_gen/build_mono_hsacos.py"
                --emit-s "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx90a/asm"
        COMMENT "Regenerating src/kernels/arch/gfx90a/asm/*.s from dev asm_gen/*.py"
        VERBATIM
    )
    add_custom_target(verify_asm_gfx90a
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx90a/asm_gen/build_mono_hsacos.py"
                --verify-dir "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gfx90a/asm"
        COMMENT "Verifying 100% byte-for-byte parity between asm_gen/*.py and asm/*.s"
        VERBATIM
    )
endif()

# ============================================================================
# Target 2: Pure-CPU Core Static Library (0% GPU — Always Builds!)
# Powers test_sybila_core_cpu & test_frontend_cpu with zero HIP dependency!
# ============================================================================
set(SYBILA_CPU_CORE_CANDIDATES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/safetensors_loader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kv/paged_kv_pool.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kv/radix_prefix_cache.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kv/shm_arc_offload.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/api/arch_detect.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/sliding_k.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ngram_spec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/lora_manager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/mixed_batch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/dp_ep.cpp
)

set(SYBILA_CPU_CORE_SRCS "")
foreach(csrc IN LISTS SYBILA_CPU_CORE_CANDIDATES)
    if(EXISTS "${csrc}")
        list(APPEND SYBILA_CPU_CORE_SRCS "${csrc}")
    endif()
endforeach()

if(SYBILA_CPU_CORE_SRCS)
    add_library(sybila_cpu_core STATIC ${SYBILA_CPU_CORE_SRCS})
    target_compile_options(sybila_cpu_core PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_include_directories(sybila_cpu_core PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    target_link_libraries(sybila_cpu_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

# ============================================================================
# Target 3: libsybila_core.so (Full GPU Runtime + KV + Engine + Models + Frontend + Vision)
# ============================================================================
set(SYBILA_REQUIRED_GPU_CORE_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/gpu_context.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/safetensors_loader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kv/paged_kv_pool.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kv/radix_prefix_cache.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kv/shm_arc_offload.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/sliding_k.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ngram_spec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/lora_manager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/mixed_batch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/dp_ep.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/unified_graph.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/scheduler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/sybila_engine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/model_registry.cpp
)

set(SYBILA_OPTIONAL_CORE_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/nemochonk/nemochonk_arch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/qwen4/qwen4_arch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/dsv41/dsv41_arch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/generic/generic_arch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/tokenizer_tekken.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/tokenizer_tiktoken.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/tokenizer_hf_bpe.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/chat_tools.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/grammar.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/spec_grammar.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/presets.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/vision_cache.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/pixtral_vit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/qwen4_vit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/dsv41_vit.cpp
)

set(ALL_GPU_CORE_PRESENT TRUE)
foreach(rsrc IN LISTS SYBILA_REQUIRED_GPU_CORE_SRCS)
    if(NOT EXISTS "${rsrc}")
        set(ALL_GPU_CORE_PRESENT FALSE)
        message(STATUS "[sybila_core] Pending GPU core TU: ${rsrc}")
    endif()
endforeach()

set(SYBILA_HAS_CORE FALSE)
if(ALL_GPU_CORE_PRESENT AND SYBILA_HAS_KERNELS)
    set(SYBILA_HAS_CORE TRUE)
    set(SYBILA_CORE_ALL_SRCS ${SYBILA_REQUIRED_GPU_CORE_SRCS})
    foreach(osrc IN LISTS SYBILA_OPTIONAL_CORE_SRCS)
        if(EXISTS "${osrc}")
            list(APPEND SYBILA_CORE_ALL_SRCS "${osrc}")
        endif()
    endforeach()

    add_library(sybila_core SHARED ${SYBILA_CORE_ALL_SRCS})
    add_dependencies(sybila_core sybila_kernels_target)
    target_compile_definitions(sybila_core PUBLIC __HIP_PLATFORM_AMD__)
    target_compile_options(sybila_core PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_include_directories(sybila_core PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
        ${ROCM_INCLUDE_DIR}
    )
    target_link_libraries(sybila_core PUBLIC
        "${SYBILA_KERNELS_SO}"
        -L${ROCM_LIB_DIR}
        amdhip64
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
    set_target_properties(sybila_core PROPERTIES
        BUILD_RPATH "${CMAKE_BINARY_DIR}:${ROCM_LIB_DIR}"
        INSTALL_RPATH "$ORIGIN:${ROCM_LIB_DIR}"
    )

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_bench.cpp")
        add_executable(sybila_bench src/main_bench.cpp)
        target_compile_options(sybila_bench PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
        target_link_libraries(sybila_bench PRIVATE sybila_core)
        set_target_properties(sybila_bench PROPERTIES
            BUILD_RPATH "${CMAKE_BINARY_DIR}:${ROCM_LIB_DIR}"
            INSTALL_RPATH "$ORIGIN:${ROCM_LIB_DIR}"
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_server.cpp")
        add_executable(sybila_server src/main_server.cpp)
        target_compile_options(sybila_server PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
        target_link_libraries(sybila_server PRIVATE sybila_core)
        set_target_properties(sybila_server PROPERTIES
            BUILD_RPATH "${CMAKE_BINARY_DIR}:${ROCM_LIB_DIR}"
            INSTALL_RPATH "$ORIGIN:${ROCM_LIB_DIR}"
        )
    endif()
endif()

# ============================================================================
# Target 4: Standalone CPU & GPU Unit Tests
# ============================================================================

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sybila_core_cpu.cpp" AND TARGET sybila_cpu_core)
    add_executable(test_sybila_core_cpu tests/test_sybila_core_cpu.cpp)
    target_compile_options(test_sybila_core_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_link_libraries(test_sybila_core_cpu PRIVATE sybila_cpu_core)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_frontend_cpu.cpp")
    set(FRONTEND_CPU_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_frontend_cpu.cpp)
    foreach(fsrc
        src/frontend/tokenizer_tekken.cpp
        src/frontend/tokenizer_tiktoken.cpp
        src/frontend/tokenizer_hf_bpe.cpp
        src/frontend/chat_tools.cpp
        src/frontend/grammar.cpp
        src/frontend/presets.cpp
        src/vision/vision_cache.cpp)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${fsrc}")
            list(APPEND FRONTEND_CPU_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/${fsrc}")
        endif()
    endforeach()
    add_executable(test_frontend_cpu ${FRONTEND_CPU_SRCS})
    target_compile_options(test_frontend_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_include_directories(test_frontend_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    if(TARGET sybila_cpu_core)
        target_link_libraries(test_frontend_cpu PRIVATE sybila_cpu_core)
    else()
        target_link_libraries(test_frontend_cpu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_grammar_cpu.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/grammar.cpp")
    add_executable(test_grammar_cpu
        tests/test_grammar_cpu.cpp
        src/frontend/grammar.cpp
    )
    target_compile_options(test_grammar_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_include_directories(test_grammar_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    if(TARGET sybila_cpu_core)
        target_link_libraries(test_grammar_cpu PRIVATE sybila_cpu_core)
    else()
        target_link_libraries(test_grammar_cpu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spec_metrics_cpu.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/sliding_k.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ngram_spec.cpp")
    add_executable(test_spec_metrics_cpu
        tests/test_spec_metrics_cpu.cpp
        src/engine/sliding_k.cpp
        src/engine/ngram_spec.cpp
    )
    target_compile_options(test_spec_metrics_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_include_directories(test_spec_metrics_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(test_spec_metrics_cpu PRIVATE Threads::Threads)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_protocols_cpu.cpp")
    set(PROTOCOLS_CPU_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_protocols_cpu.cpp)
    foreach(psrc
        src/frontend/chat_tools.cpp
        src/frontend/tokenizer_tekken.cpp
        src/frontend/tokenizer_tiktoken.cpp
        src/frontend/tokenizer_hf_bpe.cpp)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${psrc}")
            list(APPEND PROTOCOLS_CPU_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/${psrc}")
        endif()
    endforeach()
    add_executable(test_protocols_cpu ${PROTOCOLS_CPU_SRCS})
    target_compile_options(test_protocols_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_include_directories(test_protocols_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    if(TARGET sybila_cpu_core)
        target_link_libraries(test_protocols_cpu PRIVATE sybila_cpu_core)
    else()
        target_link_libraries(test_protocols_cpu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_gateway.cpp")
    add_executable(sybila_gateway src/main_gateway.cpp)
    target_compile_options(sybila_gateway PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_include_directories(sybila_gateway PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(sybila_gateway PRIVATE Threads::Threads)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gateway_cpu.cpp")
    add_executable(test_gateway_cpu tests/test_gateway_cpu.cpp)
    target_compile_options(test_gateway_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_include_directories(test_gateway_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(test_gateway_cpu PRIVATE Threads::Threads)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lora_cpu.cpp" AND TARGET sybila_cpu_core)
    add_executable(test_lora_cpu tests/test_lora_cpu.cpp)
    target_compile_options(test_lora_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_link_libraries(test_lora_cpu PRIVATE sybila_cpu_core)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spec_grammar_mixed_cpu.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/grammar.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/spec_grammar.cpp" AND
   TARGET sybila_cpu_core)
    add_executable(test_spec_grammar_mixed_cpu
        tests/test_spec_grammar_mixed_cpu.cpp
        src/frontend/grammar.cpp
        src/frontend/spec_grammar.cpp
    )
    target_compile_options(test_spec_grammar_mixed_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_include_directories(test_spec_grammar_mixed_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    target_link_libraries(test_spec_grammar_mixed_cpu PRIVATE sybila_cpu_core)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_generic_arch_cpu.cpp" AND TARGET sybila_cpu_core)
    add_executable(test_generic_arch_cpu tests/test_generic_arch_cpu.cpp)
    target_compile_options(test_generic_arch_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_link_libraries(test_generic_arch_cpu PRIVATE sybila_cpu_core)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dp_ep_cpu.cpp" AND TARGET sybila_cpu_core)
    add_executable(test_dp_ep_cpu tests/test_dp_ep_cpu.cpp)
    target_compile_options(test_dp_ep_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_link_libraries(test_dp_ep_cpu PRIVATE sybila_cpu_core)
endif()

foreach(gpu_test test_common_kernels_gpu test_arch_kernels_gpu test_lora_gpu test_generic_gqa_gpu test_dsv41_ep_dedup_gpu test_dp_ep_gpu)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${gpu_test}.cpp" AND SYBILA_HAS_KERNELS)
        add_executable(${gpu_test} tests/${gpu_test}.cpp)
        add_dependencies(${gpu_test} sybila_kernels_target)
        target_compile_definitions(${gpu_test} PRIVATE __HIP_PLATFORM_AMD__)
        target_compile_options(${gpu_test} PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
        target_include_directories(${gpu_test} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${ROCM_INCLUDE_DIR}
        )
        target_link_libraries(${gpu_test} PRIVATE
            "${SYBILA_KERNELS_SO}"
            -L${ROCM_LIB_DIR}
            amdhip64
            Threads::Threads
            ${CMAKE_DL_LIBS}
        )
        set_target_properties(${gpu_test} PROPERTIES
            BUILD_RPATH "${CMAKE_BINARY_DIR}:${ROCM_LIB_DIR}"
        )
    endif()
endforeach()
