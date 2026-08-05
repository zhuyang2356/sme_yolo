#!/usr/bin/env python3
"""
验证 ONNX / PyTorch 的输出 shape 是否与 C++ 端的 DFL 解码对齐.

用法:
    source /media/zhuyang/E/ana/etc/profile.d/conda.sh && conda activate yolo11_env
    cd /media/zhuyang/E/proj2/yolov11/sme_yolo_project
    python deploy/tools/verify_onnx.py exported_models/sme_yolo.onnx
"""

import sys
import os
import numpy as np

def main():
    onnx_path = sys.argv[1] if len(sys.argv) > 1 else "exported_models/sme_yolo.onnx"

    import onnx
    import onnxruntime as ort

    if not os.path.exists(onnx_path):
        print(f"ERROR: {onnx_path} 不存在")
        sys.exit(1)

    m = onnx.load(onnx_path)
    print("=== ONNX 输入/输出 ===")
    for inp in m.graph.input:
        shape = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
        print(f"  in : {inp.name} {shape}")
    for out in m.graph.output:
        shape = [d.dim_value if d.dim_value > 0 else d.dim_param for d in out.type.tensor_type.shape.dim]
        print(f"  out: {out.name} {shape}")

    # ONNX Runtime 跑一次
    sess = ort.InferenceSession(onnx_path)
    dummy = np.random.randn(1, 3, 640, 640).astype(np.float32)
    outs = sess.run(None, {"images": dummy})

    print("\n=== ORT 实际输出 ===")
    for i, o in enumerate(outs):
        print(f"  output[{i}] shape={o.shape}, dtype={o.dtype}, "
              f"min={o.min():.3f}, max={o.max():.3f}")

    # 检查 channel = 4*reg_max + nc = 70 (reg_max=16, nc=6)
    expected_channels = 4 * 16 + 6
    for i, o in enumerate(outs):
        c = o.shape[1]
        ok = "OK" if c == expected_channels else f"WRONG (expect {expected_channels})"
        print(f"  output[{i}] channel={c}  -> {ok}")

    # 与 PyTorch 实际值比较 (验证 DFL 解码方向)
    print("\n=== PyTorch 实际输出 (用于 C++ 后处理对齐) ===")
    sys.path.insert(0, ".")
    import torch
    from models.model import SMEYOLO

    ckpt_path = "runs/train/sme_yolo_pcb/best.pt"
    if os.path.exists(ckpt_path):
        model = SMEYOLO(nc=6, use_nwd=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        with torch.no_grad():
            torch_outs = model(torch.from_numpy(dummy))
        for i, t in enumerate(torch_outs):
            tn = t.numpy()
            onnx_o = outs[i]
            diff = np.abs(tn - onnx_o).max()
            print(f"  level {i}: torch shape={tuple(t.shape)}, "
                  f"|torch-onnx|.max={diff:.2e}")
    else:
        print(f"  (未找到 {ckpt_path}, 跳过 PyTorch 对齐验证)")


if __name__ == "__main__":
    main()
