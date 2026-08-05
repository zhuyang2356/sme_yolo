cmake_minimum_required(VERSION 3.18)
project(sme_ncnn_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# Find NCNN
find_path(NCNN_INCLUDE_DIRS ncnn/net.h PATHS
    /home/admin/proj/ncnn/build/install/include
    /usr/local/include
    NO_DEFAULT_PATH)
find_library(NCNN_LIBRARIES ncnn PATHS
    /home/admin/proj/ncnn/build/install/lib
    /usr/local/lib
    NO_DEFAULT_PATH)

if(NOT NCNN_INCLUDE_DIRS)
    find_path(NCNN_INCLUDE_DIRS ncnn/net.h)
endif()
if(NOT NCNN_LIBRARIES)
    find_library(NCNN_LIBRARIES ncnn)
endif()

if(NOT NCNN_INCLUDE_DIRS)
    message(FATAL_ERROR "NCNN include directory not found!")
endif()
if(NOT NCNN_LIBRARIES)
    message(FATAL_ERROR "NCNN library not found!")
endif()

message(STATUS "NCNN include: ${NCNN_INCLUDE_DIRS}")
message(STATUS "NCNN library: ${NCNN_LIBRARIES}")

# Find OpenCV (system install at /usr/local/)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

if(NOT OpenCV_FOUND)
    message(FATAL_ERROR "OpenCV not found!")
endif()

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")

include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}
    ${NCNN_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

set(SOURCES
    src/ncnn_engine.cpp
    src/preprocess.cpp
    src/postprocess.cpp
    src/main.cpp
)

add_executable(sme_ncnn_infer ${SOURCES})

target_link_libraries(sme_ncnn_infer
    ${NCNN_LIBRARIES}
    ${OpenCV_LIBS}
    pthread
    gomp
)

target_compile_options(sme_ncnn_infer PRIVATE -Wall -Wextra -O3 -fopenmp)

# Installation
install(TARGETS sme_ncnn_infer RUNTIME DESTINATION bin)
