#include "preprocess.h"
#include <opencv2/imgproc.hpp>

void letterbox_resize(const cv::Mat& img, cv::Mat& out,
                     float& scale, int& padW, int& padH,
                     int targetW, int targetH) {
    int origW = img.cols, origH = img.rows;
    scale = std::min((float)targetW / origW, (float)targetH / origH);
    int newW = (int)(origW * scale), newH = (int)(origH * scale);

    cv::Mat resized;
    cv::resize(img, resized, {newW, newH}, 0, 0, cv::INTER_LINEAR);

    padW = (targetW - newW) / 2;
    padH = (targetH - newH) / 2;

    out = cv::Mat(targetH, targetW, img.type(), cv::Scalar(114, 114, 114));
    resized.copyTo(out({padW, padH, newW, newH}));
}

void convert_to_ncnn_mat(const cv::Mat& padded, ncnn::Mat& out, int W, int H) {
    // from_pixels() takes uint8_t BGR pixels and allocates its own owned memory.
    // PIXEL_BGR2RGB converts BGR→RGB and also divides by 255 internally.
    out = ncnn::Mat::from_pixels(padded.data, ncnn::Mat::PIXEL_BGR2RGB, W, H);
    // No further normalization needed; PIXEL_BGR2RGB already scaled by 1/255.
}
