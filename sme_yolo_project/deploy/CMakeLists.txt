cmake_minimum_required(VERSION 3.18)
project(sme_yolo_trt CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# ====== 路径配置 ======
# 优先用环境变量覆盖, 否则用默认值
set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT root")
set(CUDA_ROOT     "$ENV{CUDA_ROOT}"     CACHE PATH "CUDA root")
set(OPENCV_ROOT   "$ENV{OPENCV_ROOT}"   CACHE PATH "OpenCV root")

if(NOT TENSORRT_ROOT)
    message(FATAL_ERROR "请先 source 包含 TensorRT 的环境, 或 set TENSORRT_ROOT=/path/to/TensorRT-x.x.x.x")
endif()

list(APPEND CMAKE_PREFIX_PATH ${TENSORRT_ROOT} ${CUDA_ROOT} ${OPENCV_ROOT})

# ====== OpenCV ======
find_package(OpenCV REQUIRED)

# ====== CUDA ======
find_package(CUDA REQUIRED)
enable_language(CUDA)

# ====== TensorRT ======
find_library(TRT_INFER   NAMES nvinfer   HINTS ${TENSORRT_ROOT}/lib REQUIRED)
find_library( TRT_ONNX   NAMES nvonnxparser HINTS ${TENSORRT_ROOT}/lib REQUIRED)

# ====== 头文件 ======
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${TENSORRT_ROOT}/include
    ${CUDA_ROOT}/include
    ${OpenCV_INCLUDE_DIRS}
)

# ====== 源文件 ======
file(GLOB SRC CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/src/*.cpp
)

add_executable(sme_yolo_det ${SRC})

target_link_libraries(sme_yolo_det PRIVATE
    ${OpenCV_LIBS}
    ${TRT_INFER}
    ${TRT_ONNX}
    ${CUDA_LIBRARIES}
    cudart
)

# nvcc 编译选项
set_target_properties(sme_yolo_det PROPERTIES
    CUDA_ARCHITECTURES "75;86;89"   # 根据你的 GPU 调整, RTX 30/40 = 86/89
)
