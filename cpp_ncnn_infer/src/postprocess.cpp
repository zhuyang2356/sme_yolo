#include "postprocess.h"
#include "config.h"
#include <cmath>

void dfl_decode_interleaved(const float* data, float* dist) {
    float exp_sum[4] = {0.f, 0.f, 0.f, 0.f};

    for (int j = 0; j < 4; ++j) {
        for (int k = 0; k < REG_MAX; ++k) {
            exp_sum[j] += std::exp(data[j * REG_MAX + k]);
        }
    }

    for (int j = 0; j < 4; ++j) {
        float acc = 0.f;
        float es = exp_sum[j];
        if (es > 0.f) {
            for (int k = 0; k < REG_MAX; ++k) {
                acc += std::exp(data[j * REG_MAX + k]) / es * (float)k;
            }
        }
        dist[j] = acc;
    }
}

void decode_feature_map(const float* feat, int featH, int featW, int stride,
                       float conf_thresh, std::vector<BBox>& out,
                       int origW, int origH, float scale, int padW, int padH) {
    const int cls_offset = REG_MAX * 4;  // 64
    const int stride_feat = featH * featW;  // number of cells per stride

    for (int gy = 0; gy < featH; ++gy) {
        for (int gx = 0; gx < featW; ++gx) {
            const int slot = gy * featW + gx;

            // Find class with highest confidence
            float best_conf = 0.f;
            int best_cls = 0;
            for (int c = 0; c < NUM_CLASSES; ++c) {
                float s = feat[slot + (cls_offset + c) * stride_feat];
                if (s > best_conf) {
                    best_conf = s;
                    best_cls = c;
                }
            }
            if (best_conf < conf_thresh) continue;

            // DFL decode
            float dist[4];
            dfl_decode_interleaved(feat + slot, dist);

            // Anchor center in padded canvas
            float ax = (gx + 0.5f) * stride;
            float ay = (gy + 0.5f) * stride;

            // Box corners
            float bx1 = ax - dist[0] * stride;
            float by1 = ay - dist[1] * stride;
            float bx2 = ax + dist[2] * stride;
            float by2 = ay + dist[3] * stride;

            // Clip to canvas
            bx1 = std::max(0.f, std::min(bx1, (float)INPUT_W));
            by1 = std::max(0.f, std::min(by1, (float)INPUT_H));
            bx2 = std::max(0.f, std::min(bx2, (float)INPUT_W));
            by2 = std::max(0.f, std::min(by2, (float)INPUT_H));

            // Inverse letterbox -> original image coordinates
            bx1 = (bx1 - padW) / scale;
            by1 = (by1 - padH) / scale;
            bx2 = (bx2 - padW) / scale;
            by2 = (by2 - padH) / scale;

            // Clip to image bounds
            bx1 = std::max(0.f, std::min(bx1, (float)origW));
            by1 = std::max(0.f, std::min(by1, (float)origH));
            bx2 = std::max(0.f, std::min(bx2, (float)origW));
            by2 = std::max(0.f, std::min(by2, (float)origH));

            BBox box;
            box.x1 = bx1;
            box.y1 = by1;
            box.x2 = bx2;
            box.y2 = by2;
            box.confidence = best_conf;
            box.class_id = best_cls;
            box.label = CLASS_NAMES[best_cls];
            out.push_back(box);
        }
    }
}

std::vector<BBox> decode_and_nms(const ncnn::Mat& out0,
                                 const ncnn::Mat& out1,
                                 const ncnn::Mat& out2,
                                 int origW, int origH,
                                 float scale, int padW, int padH,
                                 float conf_thresh, float nms_thresh) {
    std::vector<BBox> all_boxes;

    // output0: 160x160, stride=8 (P3, largest feature map)
    decode_feature_map((const float*)out0.data,
                       out0.h, out0.w, STRIDE[0],
                       conf_thresh, all_boxes, origW, origH, scale, padW, padH);

    // output1: 80x80, stride=16 (P4)
    decode_feature_map((const float*)out1.data,
                       out1.h, out1.w, STRIDE[1],
                       conf_thresh, all_boxes, origW, origH, scale, padW, padH);

    // output2: 40x40, stride=32 (P5, smallest feature map)
    decode_feature_map((const float*)out2.data,
                       out2.h, out2.w, STRIDE[2],
                       conf_thresh, all_boxes, origW, origH, scale, padW, padH);

    // NMS per class
    std::vector<BBox> result;
    for (int cls = 0; cls < NUM_CLASSES; ++cls) {
        std::vector<BBox> cls_boxes;
        for (auto& b : all_boxes) {
            if (b.class_id == cls) {
                cls_boxes.push_back(b);
            }
        }

        if (cls_boxes.empty()) continue;

        // Sort by confidence
        std::sort(cls_boxes.begin(), cls_boxes.end(),
                  [](const BBox& a, const BBox& b) {
                      return a.confidence > b.confidence;
                  });

        std::vector<bool> suppressed(cls_boxes.size(), false);

        for (size_t i = 0; i < cls_boxes.size(); ++i) {
            if (suppressed[i]) continue;
            result.push_back(cls_boxes[i]);

            for (size_t j = i + 1; j < cls_boxes.size(); ++j) {
                if (suppressed[j]) continue;

                float x1 = std::max(cls_boxes[i].x1, cls_boxes[j].x1);
                float y1 = std::max(cls_boxes[i].y1, cls_boxes[j].y1);
                float x2 = std::min(cls_boxes[i].x2, cls_boxes[j].x2);
                float y2 = std::min(cls_boxes[i].y2, cls_boxes[j].y2);

                float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
                float area1 = (cls_boxes[i].x2 - cls_boxes[i].x1) *
                              (cls_boxes[i].y2 - cls_boxes[i].y1);
                float area2 = (cls_boxes[j].x2 - cls_boxes[j].x1) *
                              (cls_boxes[j].y2 - cls_boxes[j].y1);
                float iou = inter / (area1 + area2 - inter + 1e-6f);

                if (iou > nms_thresh) {
                    suppressed[j] = true;
                }
            }
        }
    }

    return result;
}
