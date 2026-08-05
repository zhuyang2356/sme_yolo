# SME-YOLO NCNN 推理 - 树莓派部署

基于 SME-YOLO 模型的 NCNN C++ 推理实现，专门适配树莓派 ARM64 环境。

## 项目结构

```
cpp_ncnn_infer/
├── CMakeLists.txt           # CMake 构建配置
├── config.h                # 模型参数配置
├── pcb_v1.onnx             # ONNX 模型（供参考）
├── include/
│   ├── common.h            # BBox/InferenceResult 结构
│   ├── ncnn_engine.h       # NCNNEngine 类
│   ├── preprocess.h        # 预处理声明
│   └── postprocess.h       # 后处理声明
├── src/
│   ├── ncnn_engine.cpp     # NCNN 引擎实现
│   ├── preprocess.cpp      # Letterbox 预处理
│   ├── postprocess.cpp     # DFL 解码 + NMS
│   └── main.cpp            # 主程序
├── pcb_v1.param            # NCNN 模型参数（从树莓派复制）
└── pcb_v1.bin              # NCNN 模型权重（从树莓派复制）
```

## 模型文件

**重要**：NCNN 模型文件（`pcb_v1.param` 和 `pcb_v1.bin`）需要在树莓派上生成后复制到本目录。

### 生成模型文件

在树莓派上执行：

```bash
cd ~/proj/ncnn/build/install/onnx_model

# 转换 ONNX -> NCNN
onnx2ncnn pcb_v1.onnx pcb_v1.param pcb_v1.bin

# 复制到本项目
cp pcb_v1.param pcb_v1.bin ~/proj/sme_yolo_project/
```

## 构建步骤

### 在树莓派上构建

```bash
cd ~/proj/sme_yolo_project/cpp_ncnn_infer

# 创建构建目录
mkdir -p build && cd build

# 配置（NCNN 和 OpenCV 已安装到 ~/proj/ncnn/build/install）
cmake .. \
    -DNCNN_INCLUDE_DIRS=/home/admin/proj/ncnn/build/install/include \
    -DNCNN_LIBRARIES=/home/admin/proj/ncnn/build/install/lib/libncnn.a \
    -DOpenCV_DIR=/home/admin/proj/opencv/build

# 编译
make -j$(nproc)

# 安装
sudo make install
```

### 或者使用 pkg-config（如果已配置）

```bash
cd ~/proj/sme_yolo_project/cpp_ncnn_infer
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

## 使用方法

### 基本推理

```bash
./sme_ncnn_infer --image test.jpg
```

### 指定模型路径

```bash
./sme_ncnn_infer --param pcb_v1.param --model pcb_v1.bin --image test.jpg
```

### 调整检测阈值

```bash
./sme_ncnn_infer --image test.jpg --conf 0.5 --nms 0.4
```

### 保存结果

```bash
./sme_ncnn_infer --image test.jpg --save result.jpg
```

### 显示结果（需要图形环境）

```bash
./sme_ncnn_infer --image test.jpg --show
```

### 完整示例

```bash
./sme_ncnn_infer \
    --param pcb_v1.param \
    --model pcb_v1.bin \
    --image ../dataset/images/test/001.jpg \
    --conf 0.3 \
    --nms 0.5 \
    --save result.jpg \
    --show
```

## 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--param` | NCNN 模型参数文件 | `pcb_v1.param` |
| `--model` | NCNN 模型权重文件 | `pcb_v1.bin` |
| `--image` | 输入图像路径 | **必需** |
| `--save` | 输出图像保存路径 | 无 |
| `--conf` | 置信度阈值 | `0.25` |
| `--nms` | NMS IoU 阈值 | `0.45` |
| `--show` | 显示结果图像 | `false` |
| `--help` | 显示帮助信息 | - |

## 模型信息

- **输入尺寸**: 640×640
- **输入名称**: `images`
- **输出名称**: `output0`, `output1`, `output2`
- **输出通道**: 70 (4×16 边框 + 6 类别)
- **检测类别**: Open, Short, Mousebite, Spur, Copper, Pin-hole

## 性能参考

| 平台 | 推理耗时 | 说明 |
|------|----------|------|
| RTX 2080 Ti (TensorRT) | ~10-15ms | CUDA 加速 |
| 树莓派 4B (NCNN) | ~40-80ms | ARM Cortex-A72 |
| 树莓派 Zero 2W | ~200-400ms | ARM Cortex-A53 |

## 依赖

- **NCNN**: >= 20240120 (已安装在树莓派)
- **OpenCV**: >= 4.8.0 (已编译)
- **CMake**: >= 3.18
- **C++**: >= 14

## 故障排除

### 1. 找不到 NCNN 或 OpenCV

确保 NCNN 和 OpenCV 已安装，并正确设置路径：

```bash
export NCNN_ROOT=/home/admin/proj/ncnn/build/install
export OpenCV_ROOT=/home/admin/proj/opencv/build
```

### 2. 模型加载失败

检查模型文件是否存在且有读取权限：

```bash
ls -la pcb_v1.param pcb_v1.bin
```

### 3. 推理结果为空

- 降低置信度阈值：`--conf 0.1`
- 检查输入图像是否正确加载
- 确认模型与图像内容匹配

### 4. 内存不足

减少 NCNN 线程数（在 `ncnn_engine.cpp` 中修改）：

```cpp
net_.opt.num_threads = 2;  // 改为 2 或 1
```
