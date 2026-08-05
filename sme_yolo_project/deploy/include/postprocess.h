#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

struct Detection {
    float x1, y1, x2, y2;  // 原图坐标 (xyxy)
    float score;
    int   class_id;
};

/**
 * @brief SME-YOLO 后处理
 *
 * 输入为 TRT 引擎的 3 个输出 (reg_max=16, nc=6):
 *   - output0: [1, 70, 80, 80]  P3/8
 *   - output1: [1, 70, 40, 40]  P4/16
 *   - output2: [1, 70, 20, 20]  P5/32
 *
 * 每个 anchor 位置 channel 分布:
 *   [0..63]   : 4 条边的 DFL 分布 (每条 16 bins)
 *   [64..69]  : 类别概率 (sigmoid)
 *
 * stride = [8, 16, 32]
 *
 * @param outputs       TRT 3 个输出 buffer
 * @param out_shapes    每个 buffer 的形状 [N,C,H,W]
 * @param batch         batch size
 * @param nc            类别数 (PCB = 6)
 * @param reg_max       DFL bins (16)
 * @param strides       {8, 16, 32}
 * @param conf_thresh   置信度阈值
 * @param iou_thresh    NMS IoU 阈值
 * @param letterbox     前处理 letterbox 信息 (用于还原到原图)
 * @param dets          输出检测结果
 */
void postprocess_sme_yolo(
    const std::vector<float*>& outputs,
    const std::vector<std::vector<int64_t>>& out_shapes,
    int batch, int nc, int reg_max,
    const std::vector<int>& strides,
    float conf_thresh, float iou_thresh,
    const struct LetterBoxInfo& letterbox,
    std::vector<std::vector<Detection>>& dets);
