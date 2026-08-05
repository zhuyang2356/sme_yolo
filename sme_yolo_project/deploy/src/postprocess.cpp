#include "postprocess.h"
#include "preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline void compute_dfl(const float* src, int reg_max, float& l, float& t, float& r, float& b)
{
    // src 长度 = 4 * reg_max
    // DFL: 取每个边 16 个 bin softmax 后加权求和
    // Ultralytics 实现: conv(softmax) -> sum(value * bin)
    // 这里直接按 softmax 概率 × bin index 加权
    float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
    for (int k = 0; k < reg_max; ++k) {
        sum0 += std::exp(src[k]);
        sum1 += std::exp(src[reg_max + k]);
        sum2 += std::exp(src[2 * reg_max + k]);
        sum3 += std::exp(src[3 * reg_max + k]);
    }
    float proj0 = 0, proj1 = 0, proj2 = 0, proj3 = 0;
    for (int k = 0; k < reg_max; ++k) {
        proj0 += k * std::exp(src[k]) / sum0;
        proj1 += k * std::exp(src[reg_max + k]) / sum1;
        proj2 += k * std::exp(src[2 * reg_max + k]) / sum2;
        proj3 += k * std::exp(src[3 * reg_max + k]) / sum3;
    }
    l = proj0; t = proj1; r = proj2; b = proj3;
}

inline float iou_xyxy(const Detection& a, const Detection& b)
{
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);
    float w  = std::max(0.f, xx2 - xx1);
    float h  = std::max(0.f, yy2 - yy1);
    float inter = w * h;
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

void nms(std::vector<Detection>& dets, float iou_thresh)
{
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<bool> keep(dets.size(), true);
    for (size_t i = 0; i < dets.size(); ++i) {
        if (!keep[i]) continue;
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (!keep[j]) continue;
            if (dets[i].class_id != dets[j].class_id) continue;
            if (iou_xyxy(dets[i], dets[j]) > iou_thresh) keep[j] = false;
        }
    }
    std::vector<Detection> out;
    for (size_t i = 0; i < dets.size(); ++i)
        if (keep[i]) out.push_back(dets[i]);
    dets = std::move(out);
}

}  // namespace

void postprocess_sme_yolo(
    const std::vector<float*>& outputs,
    const std::vector<std::vector<int64_t>>& out_shapes,
    int batch, int nc, int reg_max,
    const std::vector<int>& strides,
    float conf_thresh, float iou_thresh,
    const LetterBoxInfo& letterbox,
    std::vector<std::vector<Detection>>& dets)
{
    dets.assign(batch, {});

    int input_w = 640;   // 假定正方形
    int input_h = 640;

    // 还原 letterbox 用: 把网络输入坐标系 -> 原图坐标系
    auto to_original = [&](float x, float y, float& ox, float& oy) {
        ox = (x - letterbox.pad_w) / letterbox.scale;
        oy = (y - letterbox.pad_h) / letterbox.scale;
    };

    for (int b = 0; b < batch; ++b) {
        std::vector<Detection> batch_dets;

        for (size_t level = 0; level < outputs.size(); ++level) {
            const float* out = outputs[level];
            const auto& shape = out_shapes[level];   // [N, C, H, W]
            int C = static_cast<int>(shape[1]);
            int H = static_cast<int>(shape[2]);
            int W = static_cast<int>(shape[3]);
            int stride = strides[level];

            // 取 batch b 的偏移
            const float* feat = out + b * C * H * W;

            // channel 布局: Ultralytics Detect 导出格式
            // 前 4*reg_max = 64 为回归, 后面 nc 为类别
            const float* reg = feat;
            const float* cls = feat + 4 * reg_max;

            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    int hw = H * W;
                    // 取各类别概率, 取最大值作为该 anchor 置信度
                    float best_score = 0.f;
                    int   best_cls   = -1;
                    for (int c = 0; c < nc; ++c) {
                        float s = cls[c * hw + y * W + x];
                        if (s > best_score) { best_score = s; best_cls = c; }
                    }
                    if (best_score < conf_thresh) continue;

                    // DFL: 4 个边各取 reg_max 长度
                    float l, t, r, bb;
                    float reg_buf[64];
                    for (int k = 0; k < 4 * reg_max; ++k)
                        reg_buf[k] = reg[k * hw + y * W + x];
                    compute_dfl(reg_buf, reg_max, l, t, r, bb);

                    // 中心点 = (x + 0.5, y + 0.5)
                    float cx = (x + 0.5f) * stride;
                    float cy = (y + 0.5f) * stride;
                    float x1 = cx - l * stride;
                    float y1 = cy - t * stride;
                    float x2 = cx + r * stride;
                    float y2 = cy + bb * stride;

                    // 还原到原图坐标
                    float ox1, oy1, ox2, oy2;
                    to_original(x1, y1, ox1, oy1);
                    to_original(x2, y2, ox2, oy2);

                    Detection det;
                    det.x1 = ox1; det.y1 = oy1;
                    det.x2 = ox2; det.y2 = oy2;
                    det.score = best_score;
                    det.class_id = best_cls;
                    batch_dets.push_back(det);
                }
            }
        }

        nms(batch_dets, iou_thresh);
        dets[b] = std::move(batch_dets);
    }
}
