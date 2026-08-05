# 验证脚本 check_ncnn_compat.py
import onnx

model = onnx.load('./onnx_output/pcb_v1.onnx')
ops = {}
for n in model.graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
for op, count in sorted(ops.items()):
    print(f"{op}: {count}")