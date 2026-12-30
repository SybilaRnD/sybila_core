cmake_minimum_required(VERSION 3.18)
project(sybila_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================================
# ROCm / HIP Toolchain (Bare-Metal Linux + MI250 / gfx90a)
# IRON COMPILER RULES:
#   NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero, NEVER :xnack-!
# ============================================================================
set(ROCM_PATH "/opt/rocm" CACHE PATH "Path to ROCm installation")
set(GPU_ARCH "gfx90a" CACHE STRING "AMDGPU target offload architecture")

find_program(HIPCC_EXECUTABLE
    NAMES hipcc
    HINTS "${ROCM_PATH}/bin" ENV ROCM_PATH
    PATH_SUFFIXES bin
)

set(ROCM_INCLUDE_DIR "${ROCM_PATH}/include")
set(ROCM_LIB_DIR "${ROCM_PATH}/lib")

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
)

# ============================================================================
# Target 1: libsybila_kernels.so (Pure gfx90a HIP, per-TU parallel .o compile)
# CRITICAL INIT-ORDER RULE (Audit D2/Q7):
#   early_rocm_env.hip MUST be listed FIRST so constructor(101) lands at
#   .init_array[0] BEFORE any __hip_module_ctor inside libsybila_kernels.so!
# ============================================================================
set(HIP_KERNEL_CANDIDATES
    # MUST BE FIRST (.init_array[0]):
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common/early_rocm_env.hip
    # Common primitives (@uni-kernels):
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common/xgmi_p2p.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common/gemm_bf16.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common/gemm_mxfp8.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common/moe_mxfp4.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common/moe_fp8.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common/norm_residual.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common/sampling_mtp.hip
    # Architecture primitives (@uni-models):
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gdp.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/dsa.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/gdn.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/qsa.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/ple.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/mla.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/arch/engram.hip
    # Vision primitives (@uni-serve):
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/vision_kernels.hip
)

set(HIP_KERNEL_SRCS "")
foreach(ksrc IN LISTS HIP_KERNEL_CANDIDATES)
    if(EXISTS "${ksrc}")
        list(APPEND HIP_KERNEL_SRCS "${ksrc}")
    else()
        message(STATUS "[sybila_core] Pending HIP kernel TU: ${ksrc}")
    endif()
endforeach()

set(SYBILA_KERNELS_SO "${CMAKE_BINARY_DIR}/libsybila_kernels.so")
set(SYBILA_HAS_KERNELS FALSE)

if(HIPCC_EXECUTABLE AND HIP_KERNEL_SRCS)
    set(SYBILA_HAS_KERNELS TRUE)
    set(SYBILA_HIP_OBJ_DIR "${CMAKE_BINARY_DIR}/hip_objs")
    file(MAKE_DIRECTORY "${SYBILA_HIP_OBJ_DIR}")

    set(SYBILA_HIP_FLAGS
        --offload-arch=${GPU_ARCH}
        -O3
        -std=c++20
        -fPIC
        -fno-fast-math
        -D__HIP_PLATFORM_AMD__
        -mllvm --amdgpu-kernarg-preload-count=16
        -I${CMAKE_CURRENT_SOURCE_DIR}/include
        -I${CMAKE_CURRENT_SOURCE_DIR}/src
        -I${ROCM_INCLUDE_DIR}
    )

    set(SYBILA_HIP_OBJECTS "")
    foreach(hip_src IN LISTS HIP_KERNEL_SRCS)
        file(RELATIVE_PATH rel_path "${CMAKE_CURRENT_SOURCE_DIR}/src" "${hip_src}")
        string(REPLACE "/" "_" obj_stem "${rel_path}")
        set(hip_obj "${SYBILA_HIP_OBJ_DIR}/${obj_stem}.o")
        add_custom_command(
            OUTPUT "${hip_obj}"
            COMMAND "${HIPCC_EXECUTABLE}" ${SYBILA_HIP_FLAGS} -c "${hip_src}" -o "${hip_obj}"
            DEPENDS "${hip_src}" ${SYBILA_PUBLIC_HEADERS}
            COMMENT "Compiling gfx90a HIP object ${rel_path}"
            VERBATIM
        )
        list(APPEND SYBILA_HIP_OBJECTS "${hip_obj}")
    endforeach()

    add_custom_command(
        OUTPUT "${SYBILA_KERNELS_SO}"
        COMMAND "${HIPCC_EXECUTABLE}"
            --offload-arch=${GPU_ARCH}
            -O3
            -shared
            -fPIC
            -Wl,-soname,libsybila_kernels.so
            -Wl,-rpath,${ROCM_LIB_DIR}
            ${SYBILA_HIP_OBJECTS}
            -o "${SYBILA_KERNELS_SO}"
        DEPENDS ${SYBILA_HIP_OBJECTS}
        COMMENT "Linking libsybila_kernels.so"
        VERBATIM
    )
    add_custom_target(sybila_kernels_target ALL DEPENDS "${SYBILA_KERNELS_SO}")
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
# Automatically enables as soon as core runtime/engine + model_registry land!
# ============================================================================
set(SYBILA_REQUIRED_GPU_CORE_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/gpu_context.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/safetensors_loader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kv/paged_kv_pool.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kv/radix_prefix_cache.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kv/shm_arc_offload.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/unified_graph.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/scheduler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/sybila_engine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/model_registry.cpp
)

set(SYBILA_OPTIONAL_CORE_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/nemochonk/nemochonk_arch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/qwen4/qwen4_arch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/dsv41/dsv41_arch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/tokenizer_tekken.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/tokenizer_tiktoken.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/tokenizer_hf_bpe.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/chat_tools.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/presets.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/vision_cache.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/pixtral_vit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/qwen4_vit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/dsv41_vit.cpp
)

# Optional HSACO loader wrapper if @uni-kernels lands src/kernels/hsaco/*.cpp
file(GLOB SYBILA_HSACO_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/hsaco/*.cpp")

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
    set(SYBILA_CORE_ALL_SRCS ${SYBILA_REQUIRED_GPU_CORE_SRCS} ${SYBILA_HSACO_SRCS})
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
# Target 4: Standalone CPU & GPU Unit Tests (Auto-Enabled Per Agent!)
# ============================================================================

# 4a. @uni-arch CPU test (0% GPU!)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sybila_core_cpu.cpp" AND TARGET sybila_cpu_core)
    add_executable(test_sybila_core_cpu tests/test_sybila_core_cpu.cpp)
    target_compile_options(test_sybila_core_cpu PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-fast-math)
    target_link_libraries(test_sybila_core_cpu PRIVATE sybila_cpu_core)
endif()

# 4b. @uni-serve Frontend CPU test (0% GPU!)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_frontend_cpu.cpp")
    set(FRONTEND_CPU_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_frontend_cpu.cpp)
    foreach(fsrc
        src/frontend/tokenizer_tekken.cpp
        src/frontend/tokenizer_tiktoken.cpp
        src/frontend/tokenizer_hf_bpe.cpp
        src/frontend/chat_tools.cpp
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

# 4d. Pure-CPU Multi-Model Gateway & Worker Supervisor (0% GPU — Always Builds!)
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

# 4c. @uni-kernels & @uni-models GPU unit tests (link directly against libsybila_kernels.so!)
foreach(gpu_test test_common_kernels_gpu test_arch_kernels_gpu)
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
