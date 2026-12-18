# MNFL: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) dedicated SM70 V100 engine.
# Server reaches it through fn/fnfl.h only; pure C++ headers behind a tiny CUDA surface;
# strictly CMAKE_CUDA_ARCHITECTURES=70, Ninja + ccache, -Werror, zero <cuda_*.h> in C++ TUs.

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
pkg_check_modules(UCX REQUIRED IMPORTED_TARGET ucx)

if (NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
    message(FATAL_ERROR "MNFL R10 requires CMAKE_CUDA_ARCHITECTURES=70 (got '${CMAKE_CUDA_ARCHITECTURES}')")
endif()

option(FNFL_WERROR "MNFL: treat all C++ and CUDA warnings as errors" ON)

set(MNFL_WARNINGS -Wall -Wextra)

function(mnfl_target_flags target)
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR})
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:${MNFL_WARNINGS}>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-Wall,-Wextra;-lineinfo;--ftz=false;--prec-div=true;--prec-sqrt=true;--fmad=true>")
    if (FNFL_WERROR)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-Werror>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings;-Xcompiler=-Werror>")
    endif()
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

# Hub-header, no-borrowed-kernel, and no-CUDA-in-C++ gate checked on every build
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_target(fnfl-check-includes
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check-includes.py ${PROJECT_SOURCE_DIR}
    COMMENT "MNFL: checking hub-header, no-borrowed-kernel, and R10 C++/CUDA header isolation"
    VERBATIM)

# Build commit stamp (fnfl_build_commit)
set(FNFL_STAMP_CPP ${CMAKE_CURRENT_BINARY_DIR}/fnfl_stamp.cpp)
add_custom_target(fnfl-stamp-gen ALL
    COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=${FNFL_STAMP_CPP} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/stamp.cmake
    BYPRODUCTS ${FNFL_STAMP_CPP}
    COMMENT "MNFL: the build stamp"
    VERBATIM)
add_library(fnfl-stamp STATIC ${FNFL_STAMP_CPP})
mnfl_target_flags(fnfl-stamp)
add_dependencies(fnfl-stamp fnfl-stamp-gen)

# Two-box PP2 link over UCX UCP / TCP (host C++ only)
add_library(mnfl-link STATIC
    xchg/life.cpp
    xchg/life.h
    xchg/link.cpp
    xchg/link.h
    xchg/link_fault.h
    xchg/slow.cpp
    xchg/slow.h)
mnfl_target_flags(mnfl-link)
target_link_libraries(mnfl-link PUBLIC PkgConfig::UCX Threads::Threads)
add_dependencies(mnfl-link fnfl-check-includes)

# In-box TP2 P2P all-reduce + swap with isolated dual-stream scratch buffers 
add_library(mnfl-tp STATIC
    xchg/tp_p2p.cu
    xchg/tp_p2p.h)
mnfl_target_flags(mnfl-tp)
target_link_libraries(mnfl-tp PUBLIC CUDA::cudart)
add_dependencies(mnfl-tp fnfl-check-includes)

# MNFL core config, CPU quant helpers, direct safetensors manifest + per-tensor quant/TP2 GPU loader
add_library(mnfl-loader STATIC
    mnfl/config.h
    mnfl/quant_ref.cpp
    mnfl/quant_ref.h
    mnfl/loader/json.cpp
    mnfl/loader/json.h
    mnfl/loader/map.cpp
    mnfl/loader/map.h
    mnfl/loader/safetensors.cpp
    mnfl/loader/safetensors.h
    mnfl/loader/manifest.cpp
    mnfl/loader/manifest.h
    mnfl/loader/quant_gpu.cu
    mnfl/loader/quant_gpu.h
    mnfl/loader/weights.cpp
    mnfl/loader/weights.h)
mnfl_target_flags(mnfl-loader)
target_link_libraries(mnfl-loader PUBLIC CUDA::cudart Threads::Threads)
add_dependencies(mnfl-loader fnfl-check-includes)

# Tekken v15 BPE tokenizer, Mistral v15 chat/tool protocol, and streaming parser (host C++17 only)
add_library(mnfl-vocab STATIC
    mnfl/vocab/tekken.cpp
    mnfl/vocab/tekken.h
    mnfl/vocab/tekken_unicode.h
    mnfl/vocab/mistral_chat.cpp
    mnfl/vocab/mistral_chat.h
    mnfl/vocab/mistral_stream_parser.cpp
    mnfl/vocab/mistral_stream_parser.h)
mnfl_target_flags(mnfl-vocab)
target_include_directories(mnfl-vocab PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
add_dependencies(mnfl-vocab fnfl-check-includes)

# SM70 Volta kernels (8 .cu files total across fn/: tp_p2p, quant_gpu, wide_residual, dense_gemm, latent_moe, gdp, sparse_mqa, sample)
add_library(mnfl-kernels STATIC
    mnfl/kernels/wide_residual.cu
    mnfl/kernels/wide_residual.h
    mnfl/kernels/dense_gemm.cu
    mnfl/kernels/dense_gemm.h
    mnfl/kernels/latent_moe.cu
    mnfl/kernels/latent_moe.h
    mnfl/kernels/gdp.cu
    mnfl/kernels/gdp.h
    mnfl/kernels/sparse_mqa.cu
    mnfl/kernels/sparse_mqa.h
    mnfl/kernels/sample.cu
    mnfl/kernels/sample.h)
mnfl_target_flags(mnfl-kernels)
target_link_libraries(mnfl-kernels PUBLIC mnfl-loader mnfl-tp CUDA::cudart)
add_dependencies(mnfl-kernels fnfl-check-includes)

# Pure C++17 40-block PP2 x TP2 runtime (zero CUDA headers)
add_library(mnfl-runtime STATIC
    mnfl/runtime/think_budget.cpp
    mnfl/runtime/think_budget.h
    mnfl/runtime/pipe.cpp
    mnfl/runtime/pipe.h
    mnfl/runtime/state_pool.cpp
    mnfl/runtime/state_pool.h
    mnfl/runtime/stage_runner.cpp
    mnfl/runtime/stage_runner.h
    mnfl/runtime/pp_link.cpp
    mnfl/runtime/pp_link.h)
mnfl_target_flags(mnfl-runtime)
target_link_libraries(mnfl-runtime PUBLIC mnfl-kernels mnfl-loader mnfl-tp mnfl-link fnfl-stamp)
add_dependencies(mnfl-runtime fnfl-check-includes)

# Engine seam implementing fn/fnfl.h for mnfl-server & mnfl-drive
add_library(mnfl-glue STATIC
    fnfl.h
    glue/mnfl_glue.cpp)
mnfl_target_flags(mnfl-glue)
target_link_libraries(mnfl-glue PUBLIC mnfl-runtime mnfl-vocab)
add_dependencies(mnfl-glue fnfl-check-includes)

# MNFL test, driver, and GPU verification binaries
add_executable(mnfl-test tools/mnfl_test.cpp)
mnfl_target_flags(mnfl-test)
target_link_libraries(mnfl-test PRIVATE mnfl-runtime)
add_dependencies(mnfl-test fnfl-check-includes)

add_executable(mnfl-vocab-test mnfl/vocab/vocab_test.cpp)
mnfl_target_flags(mnfl-vocab-test)
target_include_directories(mnfl-vocab-test PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(mnfl-vocab-test PRIVATE mnfl-vocab)
add_dependencies(mnfl-vocab-test fnfl-check-includes)

add_executable(mnfl-drive tools/mnfl_drive.cpp)
mnfl_target_flags(mnfl-drive)
target_link_libraries(mnfl-drive PRIVATE mnfl-glue)
add_dependencies(mnfl-drive fnfl-check-includes)

add_executable(mnfl-gpu-check tools/mnfl_gpu_check.cpp)
mnfl_target_flags(mnfl-gpu-check)
target_link_libraries(mnfl-gpu-check PRIVATE mnfl-kernels mnfl-loader mnfl-tp fnfl-stamp)
add_dependencies(mnfl-gpu-check fnfl-check-includes)

add_executable(mnfl-test-m1a mnfl/kernels/test_m1a.cpp)
mnfl_target_flags(mnfl-test-m1a)
target_link_libraries(mnfl-test-m1a PRIVATE mnfl-kernels mnfl-loader mnfl-tp)
add_dependencies(mnfl-test-m1a fnfl-check-includes)

add_executable(mnfl-test-m1b mnfl/kernels/test_m1b.cpp)
mnfl_target_flags(mnfl-test-m1b)
target_link_libraries(mnfl-test-m1b PRIVATE mnfl-kernels mnfl-loader mnfl-tp fnfl-stamp)
add_dependencies(mnfl-test-m1b fnfl-check-includes)
