#include "ncnn_engine.h"
#include "preprocess.h"
#include "postprocess.h"
#include <iostream>

NCNNEngine::NCNNEngine(const std::string& paramPath,
                       const std::string& modelPath) {
    net_.opt.use_vulkan_compute = false;
    net_.opt.use_bf16_storage = true;
    net_.opt.num_threads = 4;

    net_.load_param(paramPath.c_str());
    net_.load_model(modelPath.c_str());

    std::cout << "[NCNN] Model loaded: " << paramPath << std::endl;
}

NCNNEngine::~NCNNEngine() {
}

InferenceResult NCNNEngine::infer(const cv::Mat& img,
                                  float conf_thresh,
                                  float nms_thresh) {
    InferenceResult result;

    // 1) Preprocess
    auto start_pre = std::chrono::high_resolution_clock::now();
    ncnn::Mat in;
    float scale;
    int padW, padH;
    preprocess(img, in, scale, padW, padH);
    auto end_pre = std::chrono::high_resolution_clock::now();
    result.preprocess_ms = std::chrono::duration<float, std::milli>(
        end_pre - start_pre).count();

    // 2) Inference
    auto start_inf = std::chrono::high_resolution_clock::now();
    ncnn::Extractor ex = net_.create_extractor();
    ex.input("images", in);

    ncnn::Mat out0, out1, out2;
    ex.extract("output0", out0);
    ex.extract("output1", out1);
    ex.extract("output2", out2);
    auto end_inf = std::chrono::high_resolution_clock::now();
    result.inference_ms = std::chrono::duration<float, std::milli>(
        end_inf - start_inf).count();

    // 3) Postprocess
    auto start_post = std::chrono::high_resolution_clock::now();
    result.boxes = postprocess(out0, out1, out2,
                               img.cols, img.rows, scale, padW, padH,
                               conf_thresh, nms_thresh);
    auto end_post = std::chrono::high_resolution_clock::now();
    result.postprocess_ms = std::chrono::duration<float, std::milli>(
        end_post - start_post).count();

    return result;
}

void NCNNEngine::preprocess(const cv::Mat& img, ncnn::Mat& in,
                           float& scale, int& padW, int& padH) {
    cv::Mat padded;
    letterbox_resize(img, padded, scale, padW, padH, input_w_, input_h_);
    convert_to_ncnn_mat(padded, in, input_w_, input_h_);
}

std::vector<BBox> NCNNEngine::postprocess(const ncnn::Mat& out0,
                                          const ncnn::Mat& out1,
                                          const ncnn::Mat& out2,
                                          int origW, int origH,
                                          float scale, int padW, int padH,
                                          float conf_thresh, float nms_thresh) {
    return decode_and_nms(out0, out1, out2, origW, origH,
                         scale, padW, padH, conf_thresh, nms_thresh);
}

std::vector<BBox> NCNNEngine::nms(std::vector<BBox>& boxes, float iou_thresh) {
    std::vector<BBox> result;
    if (boxes.empty()) return result;

    std::sort(boxes.begin(), boxes.end(),
              [](const BBox& a, const BBox& b) {
                  return a.confidence > b.confidence;
              });

    std::vector<bool> suppressed(boxes.size(), false);

    for (size_t i = 0; i < boxes.size(); ++i) {
        if (suppressed[i]) continue;

        result.push_back(boxes[i]);

        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (suppressed[j] || boxes[j].class_id != boxes[i].class_id)
                continue;

            float x1 = std::max(boxes[i].x1, boxes[j].x1);
            float y1 = std::max(boxes[i].y1, boxes[j].y1);
            float x2 = std::min(boxes[i].x2, boxes[j].x2);
            float y2 = std::min(boxes[i].y2, boxes[j].y2);

            float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
            float area1 = (boxes[i].x2 - boxes[i].x1) * (boxes[i].y2 - boxes[i].y1);
            float area2 = (boxes[j].x2 - boxes[j].x1) * (boxes[j].y2 - boxes[j].y1);
            float iou = inter / (area1 + area2 - inter + 1e-6f);

            if (iou > iou_thresh) suppressed[j] = true;
        }
    }

    return result;
}
