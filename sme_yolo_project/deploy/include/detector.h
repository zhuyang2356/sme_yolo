#pragma once

#include "trt_engine.h"
#include "preprocess.h"
#include "postprocess.h"

#include <string>
#include <vector>

class SmeYoloDetector {
public:
    SmeYoloDetector(const std::string& engine_path,
                    int nc = 6,
                    int reg_max = 16,
                    int input_size = 640,
                    float conf_thresh = 0.25f,
                    float iou_thresh  = 0.45f);

    /**
     * @brief 检测一张 BGR 图像
     * @return 每张图的检测结果
     */
    std::vector<Detection> detect(const cv::Mat& bgr);

    void draw(cv::Mat& img, const std::vector<Detection>& dets);

    const std::vector<std::string>& class_names() const { return class_names_; }
    void set_class_names(const std::vector<std::string>& names) { class_names_ = names; }

private:
    TrtEngine engine_;
    int  nc_;
    int  reg_max_;
    int  input_size_;
    float conf_thresh_;
    float iou_thresh_;

    std::vector<int>        strides_ = {8, 16, 32};
    std::vector<std::string> class_names_ = {
        "missing_hole", "mouse_bite", "open_circuit",
        "short", "spur", "spurious_copper"
    };
};
