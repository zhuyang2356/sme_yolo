#include "preprocess.h"
#include "config.h"
#include <algorithm>

void letterbox_resize(
    const cv::Mat& img,
    cv::Mat&       out,
    float&         scale,
    int&           padW,
    int&           padH,
    int            targetW,
    int            targetH,
    const cv::Scalar& padColor)
{
    int origW = img.cols;
    int origH = img.rows;

    // Compute scale so the longer side fits target
    scale = std::min(static_cast<float>(targetW) / origW,
                     static_cast<float>(targetH) / origH);

    int newW = static_cast<int>(origW * scale);
    int newH = static_cast<int>(origH * scale);

    // Resize with INTER_LINEAR (fast and good quality)
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);

    // Pad to target size
    padW = (targetW  - newW) / 2;
    padH = (targetH - newH) / 2;

    out = cv::Mat(targetH, targetW, img.type(), padColor);
    resized.copyTo(out(cv::Rect(padW, padH, newW, newH)));
}

void preprocess_batch(
    const std::vector<cv::Mat>& images,
    float*                       hostInput,
    int                          batchSize,
    int                          targetW,
    int                          targetH)
{
    for (int b = 0; b < batchSize; ++b) {
        cv::Mat padded;
        float scale;
        int padW, padH;
        letterbox_resize(images[b], padded, scale, padW, padH, targetW, targetH);

        // Convert HWC → CHW, BGR → RGB, normalize to [0,1] then scale to [-1,1]
        // (matching PyTorch ToTensor + Normalize(mean=[0,0,0], std=[255,255,255]))
        cv::Mat floatImg;
        padded.convertTo(floatImg, CV_32FC3, 1.0f / 255.0f);  // [0,1]

        std::vector<cv::Mat> channels(3);
        cv::split(floatImg, channels.data());

        float* ptr = hostInput + b * 3 * targetW * targetH;
        for (int c = 0; c < 3; ++c) {
            memcpy(ptr + c * targetW * targetH,
                   channels[c].ptr<float>(),
                   targetW * targetH * sizeof(float));
        }
    }
}
