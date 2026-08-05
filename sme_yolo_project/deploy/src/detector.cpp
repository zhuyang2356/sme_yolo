#include "detector.h"
#include <numeric>

SmeYoloDetector::SmeYoloDetector(const std::string& engine_path,
                                 int nc, int reg_max, int input_size,
                                 float conf_thresh, float iou_thresh)
    : nc_(nc), reg_max_(reg_max), input_size_(input_size),
      conf_thresh_(conf_thresh), iou_thresh_(iou_thresh)
{
    if (!engine_.loadEngine(engine_path)) {
        throw std::runtime_error("Failed to load TRT engine: " + engine_path);
    }
}

std::vector<Detection> SmeYoloDetector::detect(const cv::Mat& bgr)
{
    // 1) LetterBox 前处理
    std::vector<float> blob;
    LetterBoxInfo lb;
    letterbox_preprocess(bgr, blob, input_size_, lb);

    // 2) TRT 推理
    auto outputs = engine_.infer(blob);

    // 3) 取 3 个输出的形状
    std::vector<float*>           out_ptrs;
    std::vector<std::vector<int64_t>> out_shapes;
    for (size_t i = 0; i < outputs.size(); ++i) {
        out_ptrs.push_back(outputs[i].data());
        out_shapes.push_back(engine_.outputs()[i].shape);
    }

    // 4) 后处理
    std::vector<std::vector<Detection>> all_dets;
    postprocess_sme_yolo(out_ptrs, out_shapes,
                         /*batch=*/1, nc_, reg_max_,
                         strides_, conf_thresh_, iou_thresh_,
                         lb, all_dets);
    return all_dets.empty() ? std::vector<Detection>{} : all_dets[0];
}

void SmeYoloDetector::draw(cv::Mat& img, const std::vector<Detection>& dets)
{
    for (auto& d : dets) {
        cv::Scalar color(rand() % 256, rand() % 256, rand() % 256);
        cv::rectangle(img, cv::Point(d.x1, d.y1), cv::Point(d.x2, d.y2), color, 2);

        std::string label = (d.class_id >= 0 && d.class_id < (int)class_names_.size())
                          ? class_names_[d.class_id] : "cls_" + std::to_string(d.class_id);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s %.2f", label.c_str(), d.score);

        int baseline = 0;
        cv::Size ts = cv::getTextSize(buf, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::rectangle(img, cv::Point(d.x1, d.y1 - ts.height - 4),
                      cv::Point(d.x1 + ts.width, d.y1), color, -1);
        cv::putText(img, buf, cv::Point(d.x1, d.y1 - 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }
}
