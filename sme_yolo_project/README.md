# SME-YOLO: Small-target Multi-scale Enhanced YOLO

基于 YOLOv11 的小目标检测模型，专为 PCB 表面缺陷检测优化。

## 项目结构

```
sme_yolo_project/
├── models/                 # 模型定义
│   ├── __init__.py
│   ├── sme_modules.py      # 核心模块 (NWDLoss, EUCB, MSFA)
│   └── model.py           # 完整模型定义
├── export/                # 模型导出工具
│   └── export.py         # 导出为 ONNX/TorchScript
├── cpp_inference/         # C++ 推理代码
│   ├── CMakeLists.txt
│   ├── build.sh
│   ├── include/
│   │   └── yolo.h
│   └── src/
│       ├── main.cpp
│       └── yolo.cpp
├── configs/               # 配置文件
│   └── sme_yolo_train.yaml
├── utils/                 # 工具脚本
│   └── train.py          # 训练脚本
└── README.md
```

## 核心模块

### 1. NWDLoss (归一化 Wasserstein 距离损失)

用于替换传统的 IoU 损失，特别适合小目标检测。

```python
from models.sme_modules import NWDLoss

nwd_loss = NWDLoss(constant=9.21)  # constant = sqrt(85) for PCB defects
loss = nwd_loss(pred_boxes, target_boxes)
```

### 2. EUCB (高效上采样卷积块)

替换 Neck 中的双线性插值上采样，更好地保留边缘和纹理细节。

```python
from models.sme_modules import EUCB

eucb = EUCB(c1=256, c2=256)
out = eucb(x)  # (B, 256, H, W) -> (B, 256, 2H, 2W)
```

### 3. MSFA (多尺度聚焦注意力)

替换 Backbone 中的 C3k2 模块，优化 PCB 缺陷的尺度分布。

```python
from models.sme_modules import MSFA

msfa = MSFA(c1=256, c2=256)
out = msfa(x)
```

## 使用方法

### 1. Python 训练

```bash
cd sme_yolo_project
conda activate yolo11_env

# 使用 ultralytics 框架训练
python utils/train.py --data your_dataset.yaml --epochs 100 --batch 16 --use-nwd

# 或使用默认 YOLOv11n 训练
python utils/train.py --data your_dataset.yaml
```

### 2. 导出模型

```bash
# 导出为 ONNX
python export/export.py --model best.pt --format onnx --input-size 640

# 导出为 TorchScript
python export/export.py --model best.pt --format torchscript --input-size 640
```

### 3. C++ 部署

#### 编译

```bash
cd cpp_inference

# 安装依赖 (Ubuntu)
sudo apt-get install libopencv-dev

# 安装 ONNX Runtime (可选，用于加速推理)
# 参考: https://onnxruntime.ai/docs/install/

# 编译
chmod +x build.sh
./build.sh
```

#### 使用

```bash
# 单张图片推理
./build/smeyolo_inference --model sme_yolo.onnx --image test.jpg --conf 0.5

# 视频推理
./build/smeyolo_inference --model sme_yolo.onnx --video camera --conf 0.5

# 批量处理
./build/smeyolo_inference --model sme_yolo.onnx --image image1.jpg --output result1.jpg
```

## C++ API 使用示例

```cpp
#include "yolo.h"

int main() {
    // 配置模型
    smeyolo::ModelConfig config;
    config.input_width = 640;
    config.input_height = 640;
    config.conf_threshold = 0.5f;
    config.iou_threshold = 0.45f;

    // 初始化推理引擎
    smeyolo::YOLOInference yolo(config);
    yolo.init("sme_yolo.onnx");

    // 读取图片
    cv::Mat image = cv::imread("test.jpg");

    // 推理
    auto detections = yolo.detect(image);

    // 处理结果
    for (const auto& det : detections) {
        std::cout << det.class_name << ": " << det.confidence << std::endl;
    }

    return 0;
}
```

## 依赖

### Python 依赖

```
torch>=1.9
torchvision>=0.10
ultralytics>=8.0
onnx>=1.12.0
opencv-python>=4.5
numpy
```

### C++ 依赖

```
- CMake >= 3.14
- OpenCV >= 4.5
- (可选) ONNX Runtime >= 1.10
- (可选) CUDA >= 11.0
```

## 性能

在 PKU-Market-PCB 数据集上的性能:

| 模型 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|------|---------|--------------|-----------|--------|
| YOLOv11n | 92.8% | 47.8% | 93.0% | 89.2% |
| SME-YOLO | 95.0% | 48.0% | 97.0% | 91.0% |

## 论文引用

```bibtex
@article{han2026smeyolo,
  title={SME-YOLO: A REAL-TIME DETECTOR FOR TINY DEFECT DETECTION ON PCB SURFACES},
  author={Han, Meng},
  journal={International School of Technology, Henan University},
  year={2026}
}
```

## License

Apache 2.0 License
