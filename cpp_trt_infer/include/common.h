#pragma once

#include <string>
#include <vector>
#include <cuda_runtime_api.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                      \
        cudaError_t __cuda_err__ = call;                                       \
        if (__cuda_err__ != cudaSuccess) {                                    \
            fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n",                       \
                    __FILE__, __LINE__, cudaGetErrorString(__cuda_err__));       \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                     \
    } while (0)

#define TRT_CHECK(call)                                                        \
    do {                                                                      \
        bool __ok__ = (call);                                                  \
        if (!__ok__) {                                                        \
            fprintf(stderr, "[TRT ERROR] %s:%d\n", __FILE__, __LINE__);         \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                     \
    } while (0)

// ── types ─────────────────────────────────────────────────────
struct BBox {
    float          x1, y1, x2, y2;
    float          confidence;
    int            class_id;
    std::string    label;
};

struct InferenceResult {
    std::vector<BBox> boxes;
    float             preprocess_ms;
    float             inference_ms;
    float             postprocess_ms;
};
