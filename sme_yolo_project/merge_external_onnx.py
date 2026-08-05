#!/usr/bin/env python3
"""
将 pcb_v1.onnx + pcb_v1.onnx.data 合并成单个 self-contained onnx.

用法:
    python merge_external_onnx.py onnx_output/pcb_v1.onnx
输出到同目录的 pcb_v1_merged.onnx
"""

import sys
import onnx
from onnx import helper, numpy_helper, external_data_helper

def merge_onx(in_path: str, out_path: str = None):
    m = onnx.load(in_path, load_external_data=False)
    # 仅在确实存在外部数据时才需要 merge
    onnx.load_external_data_for_model(m, location=in_path + ".data")
    # 写出时强制内嵌所有权重
    onnx.save(onnx.shape_inference.infer_shapes(m), out_path, save_as_external_data=False)
    print(f"Done -> {out_path}")

if __name__ == "__main__":
    in_path = sys.argv[1] if len(sys.argv) > 1 else "onnx_output/pcb_v1.onnx"
    out_path = in_path.replace(".onnx", "_merged.onnx")
    merge_onx(in_path, out_path)
