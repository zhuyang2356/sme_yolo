# NCNN 树莓派部署完整计划

> 为 SME-YOLO 模型实现 NCNN 推理框架，支持在树莓派等 ARM 设备上部署

**项目路径**: `/media/zhuyang/E/proj2/yolov11`

**目标硬件**: 树莓派 4B (ARM Cortex-A72)

---

## 项目结构概览

```
yolov11/
├── sme_yolo_project/                    # 现有训练项目
│   ├── exported_models/
│   │   ├── sme_yolo.onnx               # 现有 ONNX 模型
│   │   └── sme_yolo.engine             # TensorRT 引擎
│   └── ...
├── cpp_trt_infer/                       # 现有 TensorRT C++ 实现
├── cpp_ncnn_infer/                      # [新建] NCNN C++ 推理 ← 主要工作
├── cmake_toolchains/                    # [新建] 交叉编译工具链配置
└── deploy_pi4/                          # [新建] 树莓派部署包
```

---

## 任务清单

- [ ] 1. 检查现有 ONNX 模型算子兼容性
- [ ] 2. 安装 ARM64 交叉编译工具链
- [ ] 3. 克隆并编译 NCNN (ARM64 版本)
- [ ] 4. 创建 cpp_ncnn_infer 目录结构
- [ ] 5. 实现 NCNNEngine C++ 类
- [ ] 6. 实现预处理和后处理代码
- [ ] 7. 创建 CMakeLists.txt 交叉编译配置
- [ ] 8. ONNX 模型转换为 NCNN 格式
- [ ] 9. 交叉编译 ARM64 可执行文件
- [ ] 10. 打包部署文件到树莓派

---

## 阶段一：PC 端准备工作

### 1.1 验证/优化 ONNX 模型

由于 NCNN 对某些 ONNX 算子支持有限，需要检查模型兼容性：

**检查当前 ONNX 模型使用的算子:**

```python
# 验证脚本 check_ncnn_compat.py
import onnx

model = onnx.load('sme_yolo_project/sme_yolo.onnx')
ops = {}
for n in model.graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
for op, count in sorted(ops.items()):
    print(f"{op}: {count}")
```

**需要特别关注的算子:**

| 算子 | 位置 | NCNN 支持 | 解决方案 |
|------|------|----------|---------|
| `Resize` | EUCB 上采样 | ✅ 支持 | nearest 模式 |
| `Sigmoid` | MSFA 注意力 | ✅ 支持 | - |
| `Mul` | MSFA 特征加权 | ✅ 支持 | - |
| `Concat` | MSFA 分支拼接 | ✅ 支持 | - |
| `Conv` (depthwise) | MSFA/EUCB | ✅ 支持 | groups 参数 |
| `BatchNorm` | 会被融合 | ✅ 支持 | - |
| `Softmax` | DFL 解码 | ⚠️ 限制 | **需用 ReLU+Exp 手动实现** |

### 1.2 NCNN 交叉编译（PC 端）

**安装交叉编译工具链:**

```bash
# ARM64 (aarch64) 交叉编译器
sudo apt install gcc-aarch64-linux-gnu g++-aarch64-linux-gnu cmake

# 安装 OpenCV 交叉编译版本
# 需要从源码编译 ARM64 版本
```

**编译 NCNN（PC 端交叉编译 ARM64 版本）:**

```bash
cd /media/zhuyang/E/proj2/ncnn/build-arm64

# 注意: 文件名是 aarch64-linux-gnu.toolchain.cmake (单数)
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchains/aarch64-linux-gnu.toolchain.cmake \
      -DNCNN_BUILD_EXAMPLES=OFF \
      -DNCNN_BUILD_TOOLS=ON \
      -DCMAKE_BUILD_TYPE=Release \
      ..

make -j$(nproc)
```

> ⚠️ **重要提示**: NCNN 仓库的 toolchain 文件名是 `aarch64-linux-gnu.toolchain.cmake`（toolchain 是单数），注意不要拼错。

---

## 阶段二：创建 NCNN C++ 推理代码

### 2.1 目录结构

```
cpp_ncnn_infer/
├── CMakeLists.txt                      # CMake 构建配置
├── config.h                           # 模型参数配置
├── include/
│   ├── common.h                       # BBox/InferenceResult 结构
│   ├── ncnn_engine.h                  # NCNNEngine 类
│   ├── preprocess.h                   # Letterbox 预处理
│   └── postprocess.h                  # DFL 解码 + NMS
└── src/
    ├── ncnn_engine.cpp                # NCNN 加载 + 推理
    ├── preprocess.cpp                 # Letterbox + BGR→RGB→CHW
    ├── postprocess.cpp                # DFL 解码 + NMS 后处理
    └── main.cpp                       # 主程序
```

### 2.2 核心代码实现

**`config.h` - 模型参数配置:**

```cpp
#pragma once

static const char* PARAM_PATH = "sme_yolo.ncnn.param";
static const char* MODEL_PATH = "sme_yolo.ncnn.bin";
static const int INPUT_W = 640, INPUT_H = 640, INPUT_C = 3;
static const int NUM_CLASSES = 6;
static const int REG_MAX = 16;
static const int NO = REG_MAX * 4 + NUM_CLASSES;  // 70

// strides 从大到小排序（按特征图尺寸从小到大）
static const int STRIDE[3] = {16, 8, 4};

static const float CONF_THRESHOLD = 0.25f;
static const float NMS_IOU_THRESHOLD = 0.45f;

static const char* CLASS_NAMES[NUM_CLASSES] = {
    "Open", "Short", "Mousebite", "Spur", "Copper", "Pin-hole"
};
```

**`common.h` - 通用数据结构:**

```cpp
#pragma once
#include <string>
#include <vector>
#include <chrono>

struct BBox {
    float x1, y1, x2, y2;
    float confidence;
    int class_id;
    std::string label;
};

struct InferenceResult {
    std::vector<BBox> boxes;
    float preprocess_ms;
    float inference_ms;
    float postprocess_ms;
};
```

**`ncnn_engine.h` - NCNN 引擎类:**

```cpp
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
    
    // 运行推理
    InferenceResult infer(const cv::Mat& img, 
                         float conf_thresh = CONF_THRESHOLD,
                         float nms_thresh = NMS_IOU_THRESHOLD);
    
    // 获取模型信息
    int getInputWidth() const { return input_w_; }
    int getInputHeight() const { return input_h_; }

private:
    ncnn::Net net_;
    int input_w_ = INPUT_W;
    int input_h_ = INPUT_H;
    
    // 预处理
    void preprocess(const cv::Mat& img, ncnn::Mat& in, 
                   float& scale, int& padW, int& padH);
    
    // 后处理（DFL 解码 + NMS）
    std::vector<BBox> postprocess(const ncnn::Mat& out0,
                                   const ncnn::Mat& out1,
                                   const ncnn::Mat& out2,
                                   int origW, int origH,
                                   float scale, int padW, int padH,
                                   float conf_thresh, float nms_thresh);
    
    // DFL 解码 (Interleaved 格式: [c0,c1,c2,c3, c0,c1,...])
    void dfl_decode(const float* data, float* dist);
    
    // NMS
    std::vector<BBox> nms(std::vector<BBox>& boxes, float iou_thresh);
};
```

**`preprocess.h` - 预处理声明:**

```cpp
#pragma once
#include <opencv2/opencv.hpp>
#include <ncnn/net.h>

// Letterbox resize 保持宽高比
void letterbox_resize(const cv::Mat& img, cv::Mat& out,
                     float& scale, int& padW, int& padH,
                     int targetW, int targetH);

// 转换为 NCNN Mat (BGR -> RGB, normalize)
void convert_to_ncnn_mat(const cv::Mat& padded, ncnn::Mat& out, int W, int H);
```

**`postprocess.h` - 后处理声明:**

```cpp
#pragma once
#include <vector>
#include "common.h"

// 解码单个特征图
void decode_feature_map(const float* feat, int featH, int featW, int stride,
                       float conf_thresh, std::vector<BBox>& out,
                       int origW, int origH, float scale, int padW, int padH);

// 合并三个尺度并执行 NMS
std::vector<BBox> decode_and_nms(const ncnn::Mat& out0,
                                 const ncnn::Mat& out1,
                                 const ncnn::Mat& out2,
                                 int origW, int origH,
                                 float scale, int padW, int padH,
                                 float conf_thresh, float nms_thresh);
```

**`ncnn_engine.cpp` - 核心推理实现:**

```cpp
#include "ncnn_engine.h"
#include "preprocess.h"
#include "postprocess.h"
#include <iostream>

NCNNEngine::NCNNEngine(const std::string& paramPath, 
                       const std::string& modelPath) {
    net_.opt.use_vulkan_compute = false;  // 树莓派无 GPU
    net_.opt.use_bf16_storage = true;      // ARM BF16 加速
    net_.opt.num_threads = 4;              // 4 核 CPU
    
    net_.load_param(paramPath.c_str());
    net_.load_model(modelPath.c_str());
    
    std::cout << "[NCNN] Model loaded: " << paramPath << std::endl;
}

NCNNEngine::~NCNNEngine() {
    // NCNN 自动清理
}

InferenceResult NCNNEngine::infer(const cv::Mat& img, 
                                  float conf_thresh,
                                  float nms_thresh) {
    InferenceResult result;
    
    // 1) Letterbox 预处理
    auto start_pre = std::chrono::high_resolution_clock::now();
    ncnn::Mat in;
    float scale; int padW, padH;
    preprocess(img, in, scale, padW, padH);
    auto end_pre = std::chrono::high_resolution_clock::now();
    result.preprocess_ms = std::chrono::duration<float, std::milli>(
        end_pre - start_pre).count();
    
    // 2) NCNN 推理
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
    
    // 3) 后处理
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

void NCNNEngine::dfl_decode(const float* data, float* dist) {
    // Interleaved 格式: [c0,c1,c2,c3, c0,c1,...]
    float exp_sum[4] = {0.f, 0.f, 0.f, 0.f};
    
    // Softmax
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < REG_MAX; ++k)
            exp_sum[j] += std::exp(data[j * REG_MAX + k]);
    
    // 投影到距离
    for (int j = 0; j < 4; ++j) {
        float acc = 0.f;
        float es = exp_sum[j];
        if (es > 0.f)
            for (int k = 0; k < REG_MAX; ++k)
                acc += std::exp(data[j*REG_MAX + k]) / es * (float)k;
        dist[j] = acc;
    }
}

std::vector<BBox> NCNNEngine::nms(std::vector<BBox>& boxes, float iou_thresh) {
    std::vector<BBox> result;
    if (boxes.empty()) return result;
    
    // 按置信度排序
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
            
            // 计算 IoU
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
```

**`preprocess.cpp` - 预处理实现:**

```cpp
#include "preprocess.h"
#include <opencv2/imgproc.hpp>

void letterbox_resize(const cv::Mat& img, cv::Mat& out,
                     float& scale, int& padW, int& padH,
                     int targetW, int targetH) {
    int origW = img.cols, origH = img.rows;
    scale = std::min((float)targetW / origW, (float)targetH / origH);
    int newW = origW * scale, newH = origH * scale;
    
    cv::Mat resized;
    cv::resize(img, resized, {newW, newH}, 0, 0, cv::INTER_LINEAR);
    
    padW = (targetW - newW) / 2;
    padH = (targetH - newH) / 2;
    
    out = cv::Mat(targetH, targetW, img.type(), cv::Scalar(114, 114, 114));
    resized.copyTo(out({padW, padH, newW, newH}));
}

void convert_to_ncnn_mat(const cv::Mat& padded, ncnn::Mat& out, int W, int H) {
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.f/255.f);
    
    // HWC -> NCNN Mat (C=H, H=W, W=1 for row-major)
    out = ncnn::Mat(W, H, (float*)rgb.data);
}
```

**`postprocess.cpp` - 后处理实现:**

```cpp
#include "postprocess.h"
#include "config.h"

void dfl_decode_interleaved(const float* data, float* dist) {
    float exp_sum[4] = {0.f, 0.f, 0.f, 0.f};
    
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < REG_MAX; ++k)
            exp_sum[j] += std::exp(data[j * REG_MAX + k]);
    
    for (int j = 0; j < 4; ++j) {
        float acc = 0.f;
        float es = exp_sum[j];
        if (es > 0.f)
            for (int k = 0; k < REG_MAX; ++k)
                acc += std::exp(data[j*REG_MAX + k]) / es * (float)k;
        dist[j] = acc;
    }
}

void decode_feature_map(const float* feat, int featH, int featW, int stride,
                       float conf_thresh, std::vector<BBox>& out,
                       int origW, int origH, float scale, int padW, int padH)
{
    const int cls_offset = REG_MAX * 4;  // 64
    
    for (int gy = 0; gy < featH; ++gy) {
        for (int gx = 0; gx < featW; ++gx) {
            int slot = gy * featW + gx;
            
            // 找最高置信度类别
            float best_conf = 0.f; int best_cls = 0;
            for (int c = 0; c < NUM_CLASSES; ++c) {
                float s = feat[(cls_offset + c) * featH * featW + slot];
                if (s > best_conf) { best_conf = s; best_cls = c; }
            }
            if (best_conf < conf_thresh) continue;
            
            // DFL 解码
            float dist[4];
            dfl_decode_interleaved(feat + slot, dist);
            
            // Anchor center
            float ax = (gx + 0.5f) * stride;
            float ay = (gy + 0.5f) * stride;
            
            // Box corners (padded canvas 空间)
            float bx1 = ax - dist[0] * stride;
            float by1 = ay - dist[1] * stride;
            float bx2 = ax + dist[2] * stride;
            float by2 = ay + dist[3] * stride;
            
            // Clip
            bx1 = std::max(0.f, std::min(bx1, (float)INPUT_W));
            by1 = std::max(0.f, std::min(by1, (float)INPUT_H));
            bx2 = std::max(0.f, std::min(bx2, (float)INPUT_W));
            by2 = std::max(0.f, std::min(by2, (float)INPUT_H));
            
            // 逆 letterbox -> 原图坐标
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
            box.x1 = bx1; box.y1 = by1;
            box.x2 = bx2; box.y2 = by2;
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
    
    // 三个尺度的 stride
    const int strides[3] = {4, 8, 16};  // 从小到大
    
    // out2: 20x20, stride=16 (最大)
    decode_feature_map((const float*)out2.data, 
                       out2.h, out2.w, strides[0],
                       conf_thresh, all_boxes, origW, origH, scale, padW, padH);
    
    // out1: 80x80, stride=8 (中等)
    decode_feature_map((const float*)out1.data, 
                       out1.h, out1.w, strides[1],
                       conf_thresh, all_boxes, origW, origH, scale, padW, padH);
    
    // out0: 160x160, stride=4 (最小)
    decode_feature_map((const float*)out0.data, 
                       out0.h, out0.w, strides[2],
                       conf_thresh, all_boxes, origW, origH, scale, padW, padH);
    
    // NMS per class
    std::vector<BBox> result;
    for (int cls = 0; cls < NUM_CLASSES; ++cls) {
        std::vector<BBox> cls_boxes;
        for (auto& b : all_boxes) {
            if (b.class_id == cls) cls_boxes.push_back(b);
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
                
                if (iou > nms_thresh) suppressed[j] = true;
            }
        }
    }
    
    return result;
}
```

**`main.cpp` - 主程序:**

```cpp
#include "ncnn_engine.h"
#include <iostream>
#include <opencv2/opencv.hpp>
#include <cstring>

void draw_boxes(cv::Mat& img, const std::vector<BBox>& boxes) {
    for (const auto& b : boxes) {
        cv::rectangle(img, 
                      cv::Point(b.x1, b.y1), 
                      cv::Point(b.x2, b.y2),
                      cv::Scalar(0, 255, 0), 2);
        
        std::string label = b.label + " " + std::to_string(b.confidence).substr(0, 4);
        cv::putText(img, label, 
                   cv::Point(b.x1, b.y1 - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5,
                   cv::Scalar(0, 255, 0), 2);
    }
}

int main(int argc, char* argv[]) {
    std::string paramPath = PARAM_PATH;
    std::string modelPath = MODEL_PATH;
    std::string imagePath;
    std::string savePath;
    bool showResult = false;
    float conf_thresh = CONF_THRESHOLD;
    float nms_thresh = NMS_IOU_THRESHOLD;
    
    // 解析命令行参数
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--param") == 0) paramPath = argv[++i];
        else if (strcmp(argv[i], "--model") == 0) modelPath = argv[++i];
        else if (strcmp(argv[i], "--image") == 0) imagePath = argv[++i];
        else if (strcmp(argv[i], "--save") == 0) savePath = argv[++i];
        else if (strcmp(argv[i], "--conf") == 0) conf_thresh = atof(argv[++i]);
        else if (strcmp(argv[i], "--nms") == 0) nms_thresh = atof(argv[++i]);
        else if (strcmp(argv[i], "--show") == 0) showResult = true;
    }
    
    if (imagePath.empty()) {
        std::cerr << "Usage: " << argv[0] 
                  << " --image <path> [--param <.param>] [--model <.bin>] "
                  << "[--conf <0.25>] [--nms <0.45>] [--save <output.jpg>] [--show]"
                  << std::endl;
        return -1;
    }
    
    cv::Mat img = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "[ERROR] Cannot load image: " << imagePath << std::endl;
        return -1;
    }
    
    std::cout << "[INFO] Image: " << img.cols << "x" << img.rows << std::endl;
    
    // 加载模型
    NCNNEngine engine(paramPath, modelPath);
    
    // 推理
    InferenceResult result = engine.infer(img, conf_thresh, nms_thresh);
    
    // 打印结果
    std::cout << "\n========== Results ==========\n";
    std::cout << "Preprocess : " << result.preprocess_ms << " ms\n";
    std::cout << "Inference  : " << result.inference_ms  << " ms\n";
    std::cout << "Postprocess: " << result.postprocess_ms << " ms\n";
    std::cout << "Detections : " << result.boxes.size()  << "\n\n";
    
    for (const auto& b : result.boxes)
        std::cout << "  [" << b.label << "] conf=" << b.confidence
                  << "  box=(" << b.x1 << ", " << b.y1 << ", "
                  << b.x2 << ", " << b.y2 << ")\n";
    
    // 可视化
    if (!savePath.empty() || showResult) {
        cv::Mat vis = img.clone();
        draw_boxes(vis, result.boxes);
        
        if (!savePath.empty()) {
            cv::imwrite(savePath, vis);
            std::cout << "\n[Saved] " << savePath << std::endl;
        }
        
        if (showResult) {
            cv::imshow("Result", vis);
            cv::waitKey(0);
        }
    }
    
    return 0;
}
```

### 2.3 CMakeLists.txt（树莓派 ARM64 编译）

```cmake
cmake_minimum_required(VERSION 3.18)
project(sme_ncnn_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ARM64 交叉编译工具链
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)

# NCNN ARM64 库路径
set(NCNN_ROOT /media/zhuyang/E/software/ncnn/build-arm64/install)
set(NCNN_INCLUDE_DIR ${NCNN_ROOT}/include)
set(NCNN_LIB_DIR ${NCNN_ROOT}/lib)

# OpenCV ARM64 库路径
set(OpenCV_DIR /media/zhuyang/E/software/opencv-arm64/build)
set(OpenCV_INCLUDE_DIRS /media/zhuyang/E/software/opencv-arm64/build/include)
set(OpenCV_LIBS_DIR /media/zhuyang/E/software/opencv-arm64/build/lib)

find_package(OpenCV REQUIRED)

include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${NCNN_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

set(SOURCES
    src/ncnn_engine.cpp
    src/preprocess.cpp
    src/postprocess.cpp
    src/main.cpp
)

add_executable(sme_ncnn_infer ${SOURCES})

target_link_directories(sme_ncnn_infer PRIVATE
    ${NCNN_LIB_DIR}
    ${OpenCV_LIBS_DIR}
)

target_link_libraries(sme_ncnn_infer
    ncnn
    opencv_core
    opencv_imgcodecs
    opencv_imgproc
    pthread
)

target_compile_options(sme_ncnn_infer PRIVATE -Wall -Wextra -O3)
```

---

## 阶段三：NCNN 模型转换（PC 端）

### 3.1 ONNX → NCNN 转换

使用 NCNN 官方工具 `onnx2ncnn`：

```bash
cd /media/zhuyang/E/proj2/yolov11/sme_yolo_project/exported_models

# 转换为 NCNN 模型
onnx2ncnn sme_yolo.onnx sme_yolo.ncnn.param sme_yolo.ncnn.bin

# 检查生成的模型
ls -lh sme_yolo.ncnn.*
```

### 3.2 模型优化（可选）

如果模型过大或存在不支持的算子，需要使用 `ncnnoptimize`：

```bash
# 优化模型
ncnnoptimize \
    sme_yolo.ncnn.param sme_yolo.ncnn.bin \
    sme_yolo_opt.ncnn.param sme_yolo_opt.ncnn.bin \
    1  # 1 = 优化标志
```

---

## 阶段四：交叉编译（PC 端）

### 4.1 编译步骤

```bash
cd /media/zhuyang/E/proj2/yolov11/cpp_ncnn_infer

mkdir build && cd build

# 使用 ARM64 工具链编译
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# 检查输出文件（应为 ARM64 架构）
file sme_ncnn_infer
# sme_ncnn_infer: ELF 64-bit LSB executable, ARM aarch64
```

### 4.2 打包部署文件

```bash
cd /media/zhuyang/E/proj2/yolov11

mkdir -p deploy_pi4
cp cpp_ncnn_infer/build/sme_ncnn_infer deploy_pi4/
cp sme_yolo_project/exported_models/sme_yolo.ncnn.param deploy_pi4/
cp sme_yolo_project/exported_models/sme_yolo.ncnn.bin deploy_pi4/
cp sme_yolo_project/dataset/images/test/*.jpg deploy_pi4/ 2>/dev/null || true

# 打包
tar -czvf deploy_pi4.tar.gz deploy_pi4/
```

---

## 阶段五：树莓派部署

### 5.1 传输文件到树莓派

```bash
# 方法1: scp 传输
scp deploy_pi4.tar.gz pi@192.168.1.100:~/

# 方法2: 使用 rsync (更高效)
rsync -avz deploy_pi4.tar.gz pi@192.168.1.100:~/
```

### 5.2 在树莓派上运行

```bash
ssh pi@192.168.1.100

tar -xzvf deploy_pi4.tar.gz
cd deploy_pi4

# 添加执行权限
chmod +x sme_ncnn_infer

# 运行推理
./sme_ncnn_infer --image test.jpg --save result.jpg

# 指定阈值
./sme_ncnn_infer --image test.jpg --conf 0.5 --nms 0.4

# 显示结果
./sme_ncnn_infer --image test.jpg --show
```

### 5.3 预期输出

```
[INFO] Image: 3034x1586
[NCNN] Model loaded: sme_yolo.ncnn.param
[NCNN] Input: 640x640
[NCNN] Outputs: output0(70,160,160) output1(70,80,80) output2(70,20,20)

========== Results ==========
Preprocess : 5.21 ms
Inference  : 45.67 ms    ← 树莓派 4B 上约 40-60ms
Postprocess: 2.34 ms
Detections : 3

  [Mousebite] conf=0.876  box=(120.1, 80.2, 200.5, 160.3)
  [Open] conf=0.723  box=(300.0, 200.0, 400.0, 300.0)
  [Spur] conf=0.651  box=(50.0, 50.0, 100.0, 100.0)
```

---

## 关键文件清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `cpp_ncnn_infer/CMakeLists.txt` | 新建 | ARM64 交叉编译配置 |
| `cpp_ncnn_infer/config.h` | 新建 | 模型参数 |
| `cpp_ncnn_infer/include/common.h` | 新建 | 通用数据结构 |
| `cpp_ncnn_infer/include/ncnn_engine.h` | 新建 | NCNN 引擎类声明 |
| `cpp_ncnn_infer/include/preprocess.h` | 新建 | 预处理声明 |
| `cpp_ncnn_infer/include/postprocess.h` | 新建 | 后处理声明 |
| `cpp_ncnn_infer/src/ncnn_engine.cpp` | 新建 | NCNN 引擎实现 |
| `cpp_ncnn_infer/src/preprocess.cpp` | 新建 | 预处理实现 |
| `cpp_ncnn_infer/src/postprocess.cpp` | 新建 | 后处理实现 |
| `cpp_ncnn_infer/src/main.cpp` | 新建 | 主程序 |
| `ncnn/build-arm64/` | 从源码编译 | NCNN ARM64 库 |
| `opencv-arm64/` | 从源码交叉编译 | OpenCV ARM64 库 |
| `sme_yolo.ncnn.param/.bin` | ONNX 转换生成 | NCNN 模型文件 |

---

## 预期性能

| 平台 | 推理耗时 | 备注 |
|------|----------|------|
| RTX 2080 Ti (TensorRT) | ~10-15ms | CUDA 加速 |
| 树莓派 4B (NCNN) | ~40-60ms | ARM Cortex-A72 |
| 树莓派 Zero 2W (NCNN) | ~200-400ms | ARM Cortex-A53 |

---

## 注意事项

1. **NCNN Softmax 限制**: NCNN 的 Softmax 算子仅支持特定维度，需要在后处理中用手动方式实现
2. **内存限制**: 树莓派 4B 建议使用 FP16 量化模型
3. **Vulkan**: 树莓派不支持 Vulkan，NCNN 使用 ARM NEON 优化
4. **ARM BF16**: 启用 `use_bf16_storage = true` 可获得更好的 ARM 性能
5. **模型参数名**: NCNN 需要与 ONNX 的输入输出名称匹配，否则需要手动修改 `.param` 文件

---

## 常见问题

### Q1: onnx2ncnn 转换失败

**原因**: ONNX 模型包含 NCNN 不支持的算子

**解决**: 
1. 检查不支持的算子类型
2. 使用 Ultralytics 的 NCNN 导出功能: `model.export(format="ncnn")`
3. 或者手动修改 ONNX 模型替换不支持的算子

### Q2: 交叉编译找不到 OpenCV

**原因**: 需要 ARM64 版本的 OpenCV

**解决**: 从源码交叉编译 OpenCV ARM64 版本:
```bash
cd /tmp
git clone https://github.com/opencv/opencv.git
cd opencv
mkdir build-arm64 && cd build-arm64
cmake -DCMAKE_TOOLCHAIN_FILE=../platforms/linux/aarch64-gnu.toolchain.cmake \
      -DCMAKE_INSTALL_PREFIX=./install ..
make -j$(nproc)
make install
```

### Q3: 推理结果与 TensorRT 不一致

**排查方向**:
1. 检查预处理是否一致 (letterbox, normalization)
2. 检查 DFL 解码通道顺序
3. 检查 NMS 阈值设置
4. 确保 NCNN 模型参数正确

---

*本文档基于 SME-YOLO v1.0，NCNN latest 生成。*
