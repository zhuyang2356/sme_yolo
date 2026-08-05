#!/usr/bin/env python3
"""
把 SME-YOLO 的 onnx 转成 TensorRT engine.

用法:
    source /media/zhuyang/E/ana/etc/profile.d/conda.sh && conda activate yolo11_env
    cd /media/zhuyang/E/proj2/yolov11/sme_yolo_project
    python deploy/tools/build_engine.py --onnx onnx_output/pcb_v1.onnx --engine exported_models/sme_yolo.engine
"""

import argparse
import io
import os
import sys


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx",   required=True, help="输入 ONNX 路径")
    p.add_argument("--engine", required=True, help="输出 TRT engine 路径")
    p.add_argument("--batch",  type=int, default=1, help="构建时使用的 batch size")
    p.add_argument("--imgsz",  type=int, default=640, help="构建时使用的图像尺寸")
    p.add_argument("--fp16",   action="store_true", default=False,
                   help="FP16 精度（TRT 11.1 Python API 不支持 BuilderFlag.FP16，此参数无效）")
    p.add_argument("--workspace", type=int, default=4, help="workspace GB")
    return p.parse_args()


def main():
    args = parse_args()

    try:
        import tensorrt as trt
    except ImportError:
        print("ERROR: tensorrt not installed", file=sys.stderr)
        sys.exit(1)

    try:
        import onnx
    except ImportError:
        print("ERROR: onnx not installed", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(args.onnx):
        print(f"ERROR: ONNX not found: {args.onnx}", file=sys.stderr)
        sys.exit(1)

    # 读取并解析 ONNX（正确加载外部权重文件 .onnx.data）
    print(f"Loading ONNX: {args.onnx}")
    onnx_path = os.path.abspath(args.onnx)
    onnx_model = onnx.load(onnx_path, load_external_data=True)

    # 确认模型正确加载
    onnx.checker.check_model(onnx_model)
    print(f"ONNX loaded OK, inputs: {[i.name for i in onnx_model.graph.input]}")

    # 把模型序列化为 bytes（包含完整权重）喂给 TRT parser
    onnx_bytes = onnx_model.SerializeToString()

    # TRT 构建
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)

    if not parser.parse(onnx_bytes):
        for i in range(parser.num_errors):
            print(f"ONNX parse error [{i}]: {parser.get_error(i)}", file=sys.stderr)
        sys.exit(1)

    print("ONNX parsed OK")

    # 动态 shape 需要 OptimizationProfile
    inp = network.get_input(0)
    inp_name = inp.name
    raw_shape = list(inp.shape)  # trt.Dims -> list
    # raw_shape 格式: [batch=-1, 3, height=-1, width=-1]
    bs = args.batch
    H, W = args.imgsz, args.imgsz
    # 把 -1 按顺序替换为 bs, H, W
    resolved_shape = []
    slot = iter([bs, H, W])
    for d in raw_shape:
        if d == -1:
            resolved_shape.append(next(slot))
        else:
            resolved_shape.append(d)
    print(f"Resolved shape for profile: {resolved_shape}")

    profile = builder.create_optimization_profile()
    profile.set_shape(input=inp_name,
                      min=resolved_shape,
                      opt=resolved_shape,
                      max=resolved_shape)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                                 args.workspace * (1 << 30))
    config.add_optimization_profile(profile)

    if args.fp16:
        print("NOTE: TRT 11.1 Python API 不支持 BuilderFlag.FP16。"
              " 如需 FP16，请用 trtexec 构建，或升级到 TRT 10+", file=sys.stderr)

    print(f"Building engine (FP32) batch={bs} imgsz={H}x{W} ...")
    engine = builder.build_serialized_network(network, config)

    if engine is None:
        print("ERROR: engine build failed", file=sys.stderr)
        sys.exit(1)

    engine_out_dir = os.path.dirname(os.path.abspath(args.engine))
    if engine_out_dir:
        os.makedirs(engine_out_dir, exist_ok=True)

    engine_bytes = bytes(engine)
    with open(args.engine, "wb") as f:
        f.write(engine_bytes)

    print(f"OK -> {args.engine} ({engine.nbytes / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
