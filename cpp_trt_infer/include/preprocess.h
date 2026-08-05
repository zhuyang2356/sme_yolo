#pragma once

#include "common.h"
#include <opencv2/opencv.hpp>

// Letterbox resize: keeps aspect ratio, pads with (114, 114, 114).
// Returns:
//   - resized image (padded to INPUT_W x INPUT_H)
//   - scale factor (ratio applied to coordinates to map back to original)
//   - padding (left, top)
void letterbox_resize(
    const cv::Mat& img,
    cv::Mat&       out,
    float&         scale,
    int&           padW,
    int&           padH,
    int            targetW,
    int            targetH,
    const cv::Scalar& padColor = cv::Scalar(114, 114, 114)
);

// Preprocess a full batch (currently BATCH_SIZE=1).
// Fills `hostInput` with layout (N,C,H,W) = (batch, 3, H, W), values in [-1,1].
void preprocess_batch(
    const std::vector<cv::Mat>& images,
    float*                       hostInput,
    int                          batchSize,
    int                          targetW,
    int                          targetH
);
