#pragma once
#include <ncnn/net.h>
#include <opencv2/opencv.hpp>
#include "common.h"
#include "config.h"

class NCNNEngine {
public:
    explicit NCNNEngine(const std::string& paramPath,
                        const std::string& modelPath);
    ~NCNNEngine();

    InferenceResult infer(const cv::Mat& img,
                         float conf_thresh = CONF_THRESHOLD,
                         float nms_thresh = NMS_IOU_THRESHOLD);

    int getInputWidth() const { return input_w_; }
    int getInputHeight() const { return input_h_; }

private:
    ncnn::Net net_;
    int input_w_ = INPUT_W;
    int input_h_ = INPUT_H;

    void preprocess(const cv::Mat& img, ncnn::Mat& in,
                   float& scale, int& padW, int& padH);

    std::vector<BBox> postprocess(const ncnn::Mat& out0,
                                  const ncnn::Mat& out1,
                                  const ncnn::Mat& out2,
                                  int origW, int origH,
                                  float scale, int padW, int padH,
                                  float conf_thresh, float nms_thresh);

    std::vector<BBox> nms(std::vector<BBox>& boxes, float iou_thresh);
};
