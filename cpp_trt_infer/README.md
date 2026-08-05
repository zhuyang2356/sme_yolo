# SME-YOLO TensorRT C++ Inference

使用 C++ 和 TensorRT 11.1 对 `sme_yolo.engine` 进行推理。

## 目录结构

```
cpp_trt_infer/
├── CMakeLists.txt          # CMake 构建配置
├── config.h                # 模型和推理参数
├── README.md
├── include/
│   ├── common.h            # CUDA/TRT 宏、工具类型
│   ├── engine.h            # TRTEngine 类声明
│   ├── preprocess.h       # 预处理声明
│   └── postprocess.h       # 后处理声明
└── src/
    ├── common.h            # 与 include/ 保持一致（CMake include_directories 穿透）
    ├── engine.cpp           # 引擎加载 & 推理
    ├── logger.cpp           # TRT 日志器
    ├── preprocess.cpp       # Letterbox + 归一化
    ├── postprocess.cpp      # DFL 解码 + NMS
    └── main.cpp             # 主程序：加载图片 → 推理 → 可视化
```

## 依赖

- CUDA 12.6
- TensorRT 11.1.0.106（C++ SDK）
- cuDNN
- OpenCV 4 (`libopencv-dev`)
- CMake >= 3.18
- g++ >= 7

## 构建

```bash
cd /media/zhuyang/E/proj2/yolov11/cpp_trt_infer
mkdir build && cd build

cmake ..  \
  -DCMAKE_BUILD_TYPE=Release \
  -DTENSORRT_ROOT=/media/zhuyang/E/ana/envs/yolo11_env/TensorRT-11.1.0.106 \
  -DCUDA_ROOT=/usr/local/cuda \
  -DCONDA_ENV_ROOT=/media/zhuyang/E/ana/envs/yolo11_env

make -j$(nproc)
```

构建产物：`build/sme_trt_infer`

## 运行

```bash
# 基本用法（使用默认路径）
./sme_trt_infer --image /path/to/image.jpg

# 指定 Engine 路径
./sme_trt_infer --engine ../sme_yolo_project/exported_models/sme_yolo.engine \
                --image /path/to/image.jpg

# 调整置信度阈值
./sme_trt_infer --image test.jpg --conf 0.5 --nms 0.4

# 保存结果图
./sme_trt_infer --image test.jpg --save result.jpg

# 显示窗口
./sme_trt_infer --image test.jpg --show
```

## 输出说明

```
========== Results ==========
Preprocess : 2.34 ms
Inference  : 12.45 ms
Postprocess: 3.21 ms
Total dets : 3

  [Open] conf=0.8765  box=(120.1, 80.2, 200.5, 160.3)
  [Short] conf=0.7234  box=(300.0, 200.0, 400.0, 300.0)
  [Mousebite] conf=0.6512  box=(50.0, 50.0, 100.0, 100.0)
```

## 模型配置（config.h）

| 参数 | 值 | 说明 |
|------|-----|------|
| `NUM_CLASSES` | 6 | PCB 缺陷类别数 |
| `REG_MAX` | 16 | DFL 分布 bins |
| `INPUT_W/H` | 640 | 模型输入分辨率 |
| `STRIDES` | 8, 16, 32 | 三个检测头的下采样步长 |
| 预处理 | BGR→RGB, /255.0 | 无 ImageNet 均值减法 |
