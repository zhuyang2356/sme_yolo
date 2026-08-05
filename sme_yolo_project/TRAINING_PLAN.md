# SME-YOLO PCB 缺陷检测训练计划

> 基于 SME-YOLO 论文，实现针对 PCB 表面缺陷的微小目标检测训练流程。
> **日期**: 2026-07-29
> **数据集**: PKU-Market-PCB (6 类缺陷)
> **训练设备**: NVIDIA GeForce RTX 2080 Ti (22GB)

---

## 1. 项目概述

SME-YOLO (Small-target Multi-scale Enhanced YOLO) 是一种针对微小目标检测优化的 YOLO 变体，专门为 PCB 表面缺陷检测设计。

### 核心改进

| 改进模块 | 类型 | 位置 | 作用 |
|---------|------|------|------|
| **NWDLoss** | 损失函数 | 检测头 Box 回归 | 用 Wasserstein 距离替代 IoU，解决微小目标定位不准确问题 |
| **MSFA** | 注意力模块 | Backbone | 多尺度聚焦注意力，捕捉 PCB 缺陷的特征模式 |
| **EUCB** | 上采样模块 | Neck | 高效上采样卷积块，恢复微小目标的细节信息 |

### 数据集统计

| 类别 | ID | 描述 |
|------|-----|------|
| missing_hole | 0 | 缺失孔 |
| mouse_bite | 1 | 鼠咬缺陷 |
| open_circuit | 2 | 开路 |
| short | 3 | 短路 |
| spur | 4 | 毛刺 |
| spurious_copper | 5 | 多余铜 |

| 数据集划分 | 图片数量 |
|-----------|---------|
| 训练集 | 485 |
| 验证集 | 103 |
| 测试集 | 105 |
| **总计** | **693** |

---

## 2. 模型架构

### 2.1 Backbone (特征提取)

```
Input (3, 640, 640)
├── Conv 3x3, stride=2  → (128, 320, 320)
├── Conv 3x3, stride=2  → (128, 160, 160)
├── C2f × 1            → (128, 160, 160)  [P3/16]
├── Conv 3x3, stride=2  → (256, 80, 80)
├── C2f × 1            → (256, 80, 80)   [P4/8]
├── Conv 3x3, stride=2  → (256, 40, 40)
├── C2f × 1            → (256, 40, 40)   [P5/4]
├── Conv 3x3, stride=2  → (512, 20, 20)
└── MSFA               → (512, 20, 20)   ← 多尺度聚焦注意力
```

### 2.2 Neck (特征融合)

```
P5 (512) ← Backbone
├── SPPF (512 → 512)
├── EUCB (512 → 256)    ← 高效上采样
│   └── Concat [256, 256] → Conv(512→256)
├── EUCB (256 → 256)    ← 高效上采样
│   └── Concat [256, 256] → Conv(512→256)
```

### 2.3 Detection Head

| 特征层 | 步长 | 特征图尺寸 | 通道数 |
|--------|------|-----------|--------|
| P3 | 8 | 80×80 | 70 (4×16 reg + 6 cls) |
| P4 | 16 | 40×40 | 70 |
| P5 | 32 | 20×20 | 70 |

---

## 3. 训练配置

### 3.1 基础参数

```yaml
epochs: 100
batch_size: 16
image_size: 640
optimizer: AdamW
lr0: 0.001
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
device: 0
workers: 4
save_period: 10
```

### 3.2 NWDLoss 配置

```python
NWDLoss(constant=9.21)  # sqrt(85) ≈ 9.21，针对 PCB 缺陷尺度分布优化
```

**公式**: NWD = exp(-W₂ / C)
- W₂: 2-Wasserstein 距离
- C: 归一化常数 (9.21)

### 3.3 MSFA 配置

```python
MSFA(c1=512, c2=512, reduction=4)
```

- 3 个并行分支 (1×11 + 11×1 十字交叉卷积)
- 针对 PCB 缺陷特征尺度优化
- 感受野覆盖 0.08%-0.1% 面积范围

### 3.4 EUCB 配置

```python
EUCB(c1=512, c2=256, scale_factor=2)
```

- 最近邻上采样 + 深度可分离卷积
- 保留微小缺陷的边缘细节

---

## 4. 数据处理流程

### 4.1 VOC → YOLO 格式转换

```
原始数据: PKU_PCB_DATASET/
├── images/CLASS_NAME/*.jpg
└── Annotations/CLASS_NAME/*.xml

转换后: sme_yolo_project/dataset/
├── images/
│   ├── train/  (70%, ~485张)
│   ├── val/    (15%, ~103张)
│   └── test/   (15%, ~105张)
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### 4.2 标注格式转换

VOC bbox 格式 (xmin, ymin, xmax, ymax) → YOLO bbox 格式:

```
class_id cx cy w h
```

其中 cx, cy, w, h 均为相对于图像宽高的归一化值 [0, 1]。

---

## 5. 训练脚本

### 5.1 启动命令

```bash
cd /media/zhuyang/E/proj2/yolov11/sme_yolo_project
bash run_training.sh
```

### 5.2 手动指定参数

```bash
source /media/zhuyang/E/ana/etc/profile.d/conda.sh
conda activate yolo11_env

python utils/train_sme_yolo.py \
    --data configs/pcb_dataset.yaml \
    --epochs 100 \
    --batch-size 16 \
    --imgsz 640 \
    --use-nwd \
    --nwd-constant 9.21 \
    --optimizer AdamW \
    --lr0 0.001 \
    --lrf 0.01 \
    --device 0 \
    --workers 4 \
    --project runs/train \
    --name sme_yolo_pcb \
    --save-period 10 \
    --verbose
```

### 5.3 快速验证 (1 epoch)

```bash
python utils/train_sme_yolo.py \
    --data configs/pcb_dataset.yaml \
    --epochs 1 \
    --batch-size 4 \
    --device 0 \
    --workers 0 \
    --name quick_test
```

---

## 6. 模型验证

### 6.1 端到端测试 (1 epoch)

```
Dataset: 485 train | 103 val | 105 test
Model: SMEYOLO with 6,539,171 parameters
Batch size: 4 | Image size: 640 | Device: cuda:0

SME-YOLO Improvements:
  [1] NWDLoss for box regression: ENABLED
      NWD constant: 9.21
  [2] EUCB (Efficient Upsampling Block) in Neck: ENABLED
  [3] MSFA (Multi-Scale Focused Attention) in Backbone: ENABLED

Results:
  Epoch 1/1 | loss=166.02 | box(NWD)=0.0022 | cls=332.02 | time=180.1s
  ✓ Best model saved (loss=166.02)
```

### 6.2 模块检查

```python
from models.model import SMEYOLO

model = SMEYOLO(nc=6, use_nwd=True)
has_nwd = hasattr(model, 'nwd_loss')  # True
has_eucb = ...  # True
has_msfa = ...  # True
```

---

## 7. 输出文件

### 7.1 训练输出

```
runs/train/sme_yolo_pcb/
├── best.pt              # 最佳模型权重
├── last.pt              # 最新模型权重
├── epoch_N.pt           # 每 N 个 epoch 的检查点
├── train_config.json     # 训练配置
└── history.json          # 训练历史记录
```

### 7.2 history.json 结构

```json
[
  {
    "epoch": 1,
    "total": 166.02,
    "box": 0.0022,
    "cls": 332.02,
    "lr": 0.00001
  },
  ...
]
```

---

## 8. 关键文件路径

| 文件 | 说明 |
|------|------|
| `sme_yolo_project/models/sme_modules.py` | NWDLoss, EUCB, MSFA 模块实现 |
| `sme_yolo_project/models/model.py` | SMEYOLO 模型定义 |
| `sme_yolo_project/utils/train_sme_yolo.py` | Standalone 训练脚本 (启用全部 3 个改进) |
| `sme_yolo_project/utils/convert_voc_to_yolo.py` | VOC → YOLO 格式转换 |
| `sme_yolo_project/configs/pcb_dataset.yaml` | 数据集配置 |
| `sme_yolo_project/run_training.sh` | 训练启动脚本 |

---

## 9. SME-YOLO 三个核心改进详解

### 9.1 NWDLoss (Normalized Wasserstein Distance Loss)

**动机**: IoU 对微小目标的位置偏差非常敏感，2 像素偏差在大目标上可忽略，但在占图像 0.1% 的缺陷上影响巨大。

**方法**: 将边界框建模为 2D 高斯分布，用 Wasserstein 距离衡量相似度。

```
B_box = (cx, cy, w, h)
N_box ~ N(μ, Σ), 其中 μ=[cx,cy], Σ=diag(w²/4, h²/4)

W₂²(N_p, N_g) = ||μ_p - μ_g||² + ||Σ_p^½ - Σ_g^½||_F²

NWD = exp(-W₂ / C)
```

### 9.2 MSFA (Multi-Scale Focused Attention)

**动机**: PCB 缺陷面积集中在 0.08%-0.1%，需要针对性的感受野设计。

**结构**:
- 初始 5×5 深度可分离卷积
- 两个 1×11 + 11×1 双分支 (主尺度)
- 一个 1×9 + 9×1 辅助分支 (细粒度)
- 通道混合层
- 卷积注意力层

### 9.3 EUCB (Efficient Upsampling Convolution Block)

**动机**: 传统双线性上采样会模糊微小目标的边缘。

**结构**:
```
输入 → 最近邻上采样(2×) → Depthwise Conv(3×3) → BN → ReLU → 1×1 Conv → 输出
```

---

## 10. 故障排查

### 训练报错 "unrecognized arguments: --pretrained"

**原因**: ultralytics 已移除该参数。
**解决**: 使用 `train_sme_yolo.py` (standalone) 或移除该参数。

### CUDA out of memory

**解决**: 减小 `--batch-size`，或使用 `--device cpu` (极慢)。

### 数据集找不到

**解决**: 运行 `python utils/convert_voc_to_yolo.py` 转换数据。

---

## 11. 预期结果

| 指标 | 预期值 |
|------|--------|
| mAP@0.5 | 0.85+ |
| mAP@0.5:0.95 | 0.50+ |
| Recall | 0.80+ |
| 训练时间 (100 epochs) | ~5-6 小时 |

> 注: 实际结果取决于数据质量、缺陷分布和超参数调优。
