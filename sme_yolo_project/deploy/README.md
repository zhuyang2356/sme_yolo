# SME-YOLO C++ TensorRT 部署

## 1. 文件结构

```
deploy/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── detector.h
│   ├── postprocess.h
│   ├── preprocess.h
│   └── trt_engine.h
├── src/
│   ├── detector.cpp
│   ├── main.cpp
│   ├── postprocess.cpp
│   ├── preprocess.cpp
│   └── trt_engine.cpp
└── tools/
    └── build_engine.py
```

## 2. 一键部署流程

### 2.1 导出 ONNX（已做过）

```bash
source /media/zhuyang/E/ana/etc/profile.d/conda.sh && conda activate yolo11_env
cd /media/zhuyang/E/proj2/yolov11/sme_yolo_project
python export_best.py --weights runs/train/sme_yolo_pcb/best.pt --nc 6 --imgsz 640
# 产出: exported_models/sme_yolo.onnx
```

### 2.2 ONNX -> TRT engine

```bash
# 在 conda 环境中安装 tensorrt (需要本机有 CUDA)
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple tensorrt

python deploy/tools/build_engine.py \
    --onnx exported_models/sme_yolo.onnx \
    --engine exported_models/sme_yolo.engine \
    --fp16
# 产出: exported_models/sme_yolo.engine
```

> 注意: TRT engine 是**绑定到具体 GPU 型号 + TensorRT 版本**的, 不同机器需要分别构建。

### 2.3 编译 C++

```bash
# 设置环境变量 (按你本机的路径)
export TENSORRT_ROOT=/usr/local/TensorRT-10.7.0.23   # 例
export CUDA_ROOT=/usr/local/cuda-12.6
export OPENCV_ROOT=/usr/local

cd /media/zhuyang/E/proj2/yolov11/sme_yolo_project/deploy
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### 2.4 运行推理

```bash
# 单张图片
./sme_yolo_det ../exported_models/sme_yolo.engine ../data/test.jpg result.jpg

# 输出示例
Inference: 6.41 ms, detections: 3
  mouse_bite 0.87 [120.3, 88.1 - 188.2, 156.7]
  short 0.81 [355.0, 210.5 - 401.4, 268.0]
  ...
```

## 3. 类别名 (`class_names`)

当前默认 PCB 6 类:
- `missing_hole` 缺孔
- `mouse_bite` 鼠咬
- `open_circuit` 开路
- `short` 短路
- `spur` 毛刺
- `spurious_copper` 多余铜箔

如果要改, 在 `main.cpp` 里:
```cpp
detector.set_class_names({"cls1", "cls2", ...});
```

## 4. 常见问题

### 4.1 output shape 对不上?
SME-YOLO 的 onnx 3 个输出应为 `[1, 70, 80, 80], [1, 70, 40, 40], [1, 70, 20, 20]`, 70 = `4*16 + 6`。
如果实际是 81 (coco), 说明导出时启用了 NMS, 需要重新导出 (本项目 export_best.py 不带 NMS)。

### 4.2 检测框全在中心点附近?
检查 `postprocess.cpp` 里 channel 顺序是否和你导出的一致。当前假设 Ultralytics 格式: 前 64 通道回归, 后 6 通道类别。

### 4.3 想要 INT8 量化?
修改 `build_engine.py` 加上 calibrator:
```python
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = YourCalibrator(...)
```

## 5. 性能参考 (RTX 3090)

| 模型 | 精度 | 输入尺寸 | 延迟 |
|------|------|----------|------|
| SME-YOLO | FP32 | 640 | ~12 ms |
| SME-YOLO | FP16 | 640 | ~6 ms  |
| SME-YOLO | INT8 | 640 | ~3 ms  |
