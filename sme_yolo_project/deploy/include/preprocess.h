#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

struct LetterBoxInfo {
    float scale;        // 缩放比例
    int pad_w;          // 横向填充
    int pad_h;          // 纵向填充
    int new_w;          // 缩放后宽度
    int new_h;          // 缩放后高度
};

/**
 * @brief LetterBox 前处理: 保持长宽比缩放 + 灰边填充
 * @param img      输入 BGR 图像
 * @param dst      输出 float 数组 (CHW, RGB, [0,1])
 * @param dst_size 目标尺寸 (e.g. 640)
 * @param info     返回 LetterBox 信息 (用于后处理还原)
 */
void letterbox_preprocess(const cv::Mat& img,
                          std::vector<float>& dst,
                          int dst_size,
                          LetterBoxInfo& info);
