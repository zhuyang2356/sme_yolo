cmake_minimum_required(VERSION 3.18)
project(sme_trt_infer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# CUDA paths
# ============================================================
set(CUDA_INCLUDE_DIR /usr/local/cuda/include)
set(CUDA_LIB_DIR    /usr/local/cuda/lib64)

# ============================================================
# TensorRT
# ============================================================
set(TENSORRT_ROOT   /media/zhuyang/E/ana/envs/yolo11_env/TensorRT-11.1.0.106)
set(CONDA_ENV_ROOT  /media/zhuyang/E/ana/envs/yolo11_env)
set(TRT_INCLUDE     ${TENSORRT_ROOT}/include)
set(TRT_LIB_DIR     ${TENSORRT_ROOT}/lib)
# Runtime .so from conda TRT package (ABI-consistent with Python)
set(TRT_RUNTIME_LIB ${CONDA_ENV_ROOT}/lib/python3.10/site-packages/tensorrt_libs/libnvinfer.so.11)

# ============================================================
# OpenCV 4
# ============================================================
find_package(OpenCV 4 REQUIRED)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")

# ============================================================
# Include directories
# ============================================================
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
    ${CUDA_INCLUDE_DIR}
    ${TRT_INCLUDE}
)

# ============================================================
# Sources
# ============================================================
set(SOURCES
    src/logger.cpp
    src/engine.cpp
    src/preprocess.cpp
    src/postprocess.cpp
    src/main.cpp
)

# ============================================================
# Executable
# ============================================================
add_executable(sme_trt_infer ${SOURCES})

target_compile_options(sme_trt_infer PRIVATE
    -Wall -Wextra -O3
    -Wno-deprecated-declarations
)

target_link_libraries(sme_trt_infer
    # TRT runtime from conda (ABI), then TRT SDK
    ${TRT_RUNTIME_LIB}
    ${TRT_LIB_DIR}/libnvinfer.so
    ${TRT_LIB_DIR}/libnvinfer_plugin.so

    # CUDA
    ${CUDA_LIB_DIR}/libcudart.so
    ${CUDA_LIB_DIR}/libcublas.so

    # OpenCV
    ${OpenCV_LIBS}

    # System
    pthread
    dl
)

# RPATH for runtime library search
set_target_properties(sme_trt_infer PROPERTIES
    BUILD_RPATH "${TRT_LIB_DIR}"
    INSTALL_RPATH "${TRT_LIB_DIR}"
)

install(TARGETS sme_trt_infer RUNTIME DESTINATION bin)
