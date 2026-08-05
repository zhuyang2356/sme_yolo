#!/usr/bin/env python3
"""
Export SME-YOLO best.pt to ONNX (simplified version).

Usage:
    source /media/zhuyang/E/ana/etc/profile.d/conda.sh && conda activate yolo11_env
    python export_best.py [--weights PATH] [--nc N] [--imgsz N] [--out DIR]

Default behaviour: exports runs/train/sme_yolo_pcb/best.pt (nc=6) to
exported_models/sme_yolo.onnx at 640x640.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from models.model import SMEYOLO  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Export SME-YOLO best.pt -> ONNX")
    p.add_argument("--weights", type=str,
                   default="runs/train/sme_yolo_pcb/best.pt",
                   help="Path to .pt checkpoint")
    p.add_argument("--nc", type=int, default=6,
                   help="Number of classes (6 for PCB dataset)")
    p.add_argument("--imgsz", type=int, default=640,
                   help="Input image size (square)")
    p.add_argument("--batch", type=int, default=1,
                   help="Batch size for the exported model")
    p.add_argument("--opset", type=int, default=12,
                   help="ONNX opset version")
    p.add_argument("--out", type=str, default="exported_models",
                   help="Output directory")
    p.add_argument("--filename", type=str, default="sme_yolo.onnx",
                   help="Output filename")
    p.add_argument("--dynamic", action="store_true",
                   help="Export with dynamic batch / spatial axes")
    p.add_argument("--no-verify", action="store_true",
                   help="Skip onnx.checker verification")
    return p.parse_args()


def load_model(weights_path: str, nc: int) -> SMEYOLO:
    print(f"Loading checkpoint: {weights_path}")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)

    # Expected format from utils/train_sme_yolo.py:
    #   { "epoch", "model_state_dict", "best_loss", "args" }
    if isinstance(ckpt, SMEYOLO):
        model = ckpt
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model = SMEYOLO(nc=nc, use_nwd=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if "best_loss" in ckpt:
            print(f"  best_loss during training: {ckpt['best_loss']:.4f}")
    elif isinstance(ckpt, dict) and "model" in ckpt and hasattr(ckpt["model"], "state_dict"):
        model = ckpt["model"]
    else:
        raise ValueError(
            "Unrecognised checkpoint format. Expected keys: "
            "'model_state_dict' (preferred) or 'model'."
        )

    return model


def main():
    args = parse_args()

    weights_path = PROJECT_ROOT / args.weights
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    out_dir = PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.filename

    # 1) Build + load
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = load_model(str(weights_path), args.nc)
    model = model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # 2) Dummy input
    dummy = torch.randn(args.batch, 3, args.imgsz, args.imgsz, device=device)

    # 3) Quick sanity forward pass before exporting
    with torch.no_grad():
        outputs = model(dummy)
    if isinstance(outputs, (list, tuple)):
        shapes = [tuple(o.shape) for o in outputs]
    else:
        shapes = [tuple(outputs.shape)]
    print(f"Forward OK, output shapes: {shapes}")

    # 4) Dynamic axes
    dynamic_axes = None
    if args.dynamic:
        dynamic_axes = {
            "images":  {0: "batch", 2: "height", 3: "width"},
            "output0": {0: "batch"},
            "output1": {0: "batch"},
            "output2": {0: "batch"},
        }
        print("Dynamic axes enabled (batch / spatial).")
    else:
        dynamic_axes = {
            "images":  {0: "batch"},
            "output0": {0: "batch"},
            "output1": {0: "batch"},
            "output2": {0: "batch"},
        }

    # 5) Export
    print(f"Exporting to ONNX: {out_path}")
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["output0", "output1", "output2"],
        dynamic_axes=dynamic_axes,
        verbose=False,
    )

    # 6) Verify
    if not args.no_verify:
        try:
            import onnx
            m = onnx.load(str(out_path))
            onnx.checker.check_model(m)
            print("ONNX checker: PASS")
        except ImportError:
            print("onnx package not installed - skipping verification.")
        except Exception as e:
            print(f"ONNX verification failed: {e}")
            sys.exit(1)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Done. File: {out_path}  ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
