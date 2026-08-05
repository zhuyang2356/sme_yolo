#include "preprocess.h"

void letterbox_preprocess(const cv::Mat& img,
                          std::vector<float>& dst,
                          int dst_size,
                          LetterBoxInfo& info)
{
    int src_w = img.cols;
    int src_h = img.rows;

    // 计算缩放比例 (取较小值以保持长宽比)
    float r = std::min(static_cast<float>(dst_size) / src_w,
                       static_cast<float>(dst_size) / src_h);
    info.scale = r;
    info.new_w = static_cast<int>(std::round(src_w * r));
    info.new_h = static_cast<int>(std::round(src_h * r));

    // 计算需要填充的灰边
    info.pad_w = (dst_size - info.new_w) / 2;
    info.pad_h = (dst_size - info.new_h) / 2;

    // 1) 缩放
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(info.new_w, info.new_h), 0, 0, cv::INTER_LINEAR);

    // 2) 填充 (114, 114, 114) - 与 YOLO 默认 letterbox 一致
    cv::Mat padded;
    int top    = info.pad_h;
    int bottom = dst_size - info.new_h - info.pad_h;
    int left   = info.pad_w;
    int right  = dst_size - info.new_w - info.pad_w;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    // 3) BGR -> RGB
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

    // 4) 归一化到 [0,1] 并转为 CHW
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

    dst.resize(3 * dst_size * dst_size);
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);
    int hw = dst_size * dst_size;
    for (int c = 0; c < 3; ++c) {
        std::memcpy(dst.data() + c * hw, channels[c].data, hw * sizeof(float));
    }
}
