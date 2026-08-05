#pragma once
#include <vector>
#include <ncnn/mat.h>
#include "common.h"

// DFL (Distribution Focal Loss) decode for interleaved format
void dfl_decode_interleaved(const float* data, float* dist);

void decode_feature_map(const float* feat, int featH, int featW, int stride,
                       float conf_thresh, std::vector<BBox>& out,
                       int origW, int origH, float scale, int padW, int padH);

std::vector<BBox> decode_and_nms(const ncnn::Mat& out0,
                                 const ncnn::Mat& out1,
                                 const ncnn::Mat& out2,
                                 int origW, int origH,
                                 float scale, int padW, int padH,
                                 float conf_thresh, float nms_thresh);
