#pragma once
#include <string>
#include <vector>
#include <chrono>

struct BBox {
    float x1, y1, x2, y2;
    float confidence;
    int class_id;
    std::string label;
};

struct InferenceResult {
    std::vector<BBox> boxes;
    float preprocess_ms;
    float inference_ms;
    float postprocess_ms;
};
