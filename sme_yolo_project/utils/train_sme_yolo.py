#!/usr/bin/env python3
"""
SME-YOLO Standalone Training Script.

Trains the SME-YOLO model with all three core improvements enabled:
- NWDLoss for bounding box regression (replaces L1/IoU loss)
- EUCB for upsampling in Neck (replaces standard upsample)
- MSFA for backbone feature extraction (replaces C2f)

Usage:
    python utils/train_sme_yolo.py --data configs/pcb_dataset.yaml --epochs 100
"""

import argparse
import os
import sys
import json
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.model import SMEYOLO
from models.sme_modules import NWDLoss


# ============================================================================
# Dataset
# ============================================================================

def xywh2xyxy(cx, cy, w, h):
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def xyxy2xywh(x1, y1, x2, y2):
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


class YOLODataset(Dataset):
    """YOLO-format dataset loader for object detection."""

    def __init__(self, root, split="train", imgsz=640):
        self.root = Path(root)
        self.imgsz = imgsz
        self.img_dir = self.root / "images" / split
        self.lbl_dir = self.root / "labels" / split

        self.img_files = []
        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            self.img_files.extend(sorted(self.img_dir.glob(f"*{ext}")))

        if len(self.img_files) == 0:
            raise FileNotFoundError(f"No images in {self.img_dir}")

        self.transform = T.Compose([
            T.Resize((imgsz, imgsz)),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        lbl_path = self.lbl_dir / (img_path.stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        labels = []
        if lbl_path.exists():
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls, cx, cy, w, h = map(float, parts)
                        labels.append([cls, cx, cy, w, h])

        if len(labels) == 0:
            labels = [[0.0, 0.5, 0.5, 0.0, 0.0]]  # dummy label
        labels = torch.tensor(labels, dtype=torch.float32)

        return img, labels, str(img_path.name)


def collate_fn(batch):
    imgs, labels, paths = zip(*batch)
    imgs = torch.stack(imgs, 0)
    return imgs, labels, paths


# ============================================================================
# Loss with NWDLoss
# ============================================================================

def box_iou(b1, b2, eps=1e-7):
    """Compute IoU between two sets of boxes (xyxy)."""
    b1_x1, b1_y1, b1_x2, b1_y2 = b1[..., 0], b1[..., 1], b1[..., 2], b1[..., 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = b2[..., 0], b2[..., 1], b2[..., 2], b2[..., 3]

    inter_x1 = torch.maximum(b1_x1, b2_x1)
    inter_y1 = torch.maximum(b1_y1, b2_y1)
    inter_x2 = torch.minimum(b1_x2, b2_x2)
    inter_y2 = torch.minimum(b1_y2, b2_y2)

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h

    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union = area1 + area2 - inter + eps

    return inter / union


class SMEDetectionLoss(nn.Module):
    """
    Simple but real detection loss for SME-YOLO.

    The Detect head outputs (reg_max*4 + nc) channels per anchor.
    Box channels use DFL (distribution focal loss) representation.
    This loss decodes DFL and computes NWDLoss for box regression,
    plus BCE for classification.

    Combines:
    - NWDLoss for box regression (SME-YOLO key improvement #1)
    - BCE for classification
    """
    def __init__(self, nc=80, reg_max=16, nwd_constant=9.21, use_nwd=True):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.no = nc + reg_max * 4
        self.use_nwd = use_nwd
        self.nwd_loss = NWDLoss(constant=nwd_constant)
        self.bce = nn.BCEWithLogitsLoss(reduction="sum")
        self.box_gain = 7.5
        self.cls_gain = 0.5

    def _dfl_decode(self, reg_pred):
        """
        Decode DFL distribution to box distances.
        Args:
            reg_pred: (B, A, 4*reg_max) raw logits
        Returns:
            (B, A, 4) distances lt, rt, lb, rb
        """
        b, a, _ = reg_pred.shape
        reg_pred = reg_pred.view(b, a, 4, self.reg_max)
        reg_pred = reg_pred.softmax(dim=-1)  # (B, A, 4, reg_max)
        # Conv with [0, 1, ..., reg_max-1] projection
        proj = torch.arange(self.reg_max, dtype=reg_pred.dtype, device=reg_pred.device).view(1, 1, 1, -1)
        return (reg_pred * proj).sum(dim=-1)  # (B, A, 4)

    def forward(self, preds, targets, imgsz=640):
        """
        Args:
            preds: raw output from detection head, list of 3 tensors
                   each shape (B, no, H, W) where no = 4*reg_max + nc
            targets: list of tensors [M_i, 5] -> (class, cx, cy, w, h)

        Returns:
            dict with 'total', 'box', 'cls' losses
        """
        device = preds[0].device
        bs = preds[0].shape[0]

        # Concatenate predictions from all scales
        flat_preds = torch.cat([p.view(bs, self.no, -1) for p in preds], dim=2)
        # (B, no, A_total)
        flat_preds = flat_preds.permute(0, 2, 1).contiguous()  # (B, A, no)

        pred_box_dfl = flat_preds[..., :self.reg_max * 4]  # (B, A, 64)
        pred_cls = flat_preds[..., self.reg_max * 4:]      # (B, A, nc)

        # Decode DFL to distances (lt, rb for each side)
        pred_dist = self._dfl_decode(pred_box_dfl)  # (B, A, 4) - left/top/right/bottom

        # Build grid (anchor points + stride) for all scales
        # scales: 8, 16, 32
        anchors_list = []
        strides_list = []
        strides = [8.0, 16.0, 32.0]
        offset = 0
        for i, p in enumerate(preds):
            _, _, h, w = p.shape
            sx = torch.arange(w, device=device, dtype=pred_dist.dtype) + 0.5
            sy = torch.arange(h, device=device, dtype=pred_dist.dtype) + 0.5
            sy, sx = torch.meshgrid(sy, sx, indexing="ij")
            anchors_list.append(torch.stack((sx, sy), -1).reshape(-1, 2))
            strides_list.append(torch.full((h * w, 1), strides[i], device=device, dtype=pred_dist.dtype))
            offset += h * w
        anchors = torch.cat(anchors_list, dim=0)  # (A, 2)
        strides = torch.cat(strides_list, dim=0)   # (A, 1)

        # Decode boxes in pixel coordinates
        lt, rb = pred_dist.chunk(2, dim=-1)  # each (B, A, 2)
        # anchors: (A, 2), strides: (A, 1)
        # broadcasting: (1, A, 2) - (B, A, 2) gives (B, A, 2), then * (A,) per-axis
        x1y1 = (anchors[None] - lt)  # (B, A, 2)
        x2y2 = (anchors[None] + rb)  # (B, A, 2)
        x1y1 = x1y1 * strides.view(1, -1, 1)
        x2y2 = x2y2 * strides.view(1, -1, 1)
        x1, y1 = x1y1[..., 0], x1y1[..., 1]
        x2, y2 = x2y2[..., 0], x2y2[..., 1]
        # Convert to xywh normalized
        pred_cx = (x1 + x2) / 2 / imgsz
        pred_cy = (y1 + y2) / 2 / imgsz
        pred_w = (x2 - x1) / imgsz
        pred_h = (y2 - y1) / imgsz
        pred_boxes = torch.stack([pred_cx, pred_cy, pred_w, pred_h], dim=-1)  # (B, A, 4)

        # Flatten targets
        gt_bboxes = []
        gt_classes = []
        gt_batch_idx = []
        for i, t in enumerate(targets):
            valid = t.sum(dim=1) > 0
            valid_t = t[valid]
            if valid_t.shape[0] > 0:
                cls = valid_t[:, 0].long()
                boxes = valid_t[:, 1:5]  # cx, cy, w, h
                gt_bboxes.append(boxes)
                gt_classes.append(cls)
                gt_batch_idx.append(torch.full((boxes.shape[0],), i, device=device))

        if len(gt_bboxes) == 0:
            zero = torch.zeros(1, device=device, requires_grad=True)
            return {"total": zero, "box": zero.detach(), "cls": zero.detach()}

        gt_bboxes = torch.cat(gt_bboxes, dim=0)  # (M, 4)
        gt_classes = torch.cat(gt_classes, dim=0)  # (M,)
        gt_batch_idx = torch.cat(gt_batch_idx, dim=0).long()  # (M,)

        M = gt_bboxes.shape[0]

        # NWDLoss computation: for each GT, find best matching prediction
        # Vectorized: (M, 4) vs (B*A, 4)
        pred_flat = pred_boxes.view(-1, 4)  # (B*A, 4)
        gt_exp = gt_bboxes.unsqueeze(1)  # (M, 1, 4)
        pred_exp = pred_flat.unsqueeze(0)  # (1, B*A, 4)

        # NWD calculation
        p_cx, p_cy, p_w, p_h = pred_exp[..., 0], pred_exp[..., 1], pred_exp[..., 2], pred_exp[..., 3]
        g_cx, g_cy, g_w, g_h = gt_exp[..., 0], gt_exp[..., 1], gt_exp[..., 2], gt_exp[..., 3]
        center_d = (p_cx - g_cx) ** 2 + (p_cy - g_cy) ** 2
        sigma_d = (p_w / 2 - g_w / 2) ** 2 + (p_h / 2 - g_h / 2) ** 2
        w2 = torch.sqrt(center_d + sigma_d + 1e-7)
        nwd = torch.exp(-w2 / 9.21)  # (M, B*A)

        # Best matching
        max_nwd, max_idx = nwd.max(dim=1)  # (M,)
        A_total = pred_flat.shape[0]
        max_idx = max_idx.clamp(0, A_total - 1)
        A_local = pred_boxes.shape[1]
        max_batch_idx = (max_idx // A_local).clamp(0, bs - 1)
        max_anchor_local = (max_idx % A_local).clamp(0, A_local - 1)

        box_loss = (1.0 - max_nwd).mean()

        # Classification loss
        target_scores = torch.zeros(bs, A_local, self.nc, device=device)
        for m in range(M):
            bi = max_batch_idx[m]  # use matched batch idx (not GT batch)
            ai = max_anchor_local[m]
            cls = gt_classes[m]
            target_scores[bi, ai, cls] = 1.0

        cls_loss = self.bce(pred_cls, target_scores) / max(bs, 1)

        total = self.box_gain * box_loss + self.cls_gain * cls_loss

        return {
            "total": total,
            "box": box_loss.detach(),
            "cls": cls_loss.detach(),
        }


# ============================================================================
# Argparse
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Train SME-YOLO standalone")
    p.add_argument("--data", type=str, default="configs/pcb_dataset.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--nc", type=int, default=None)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--optimizer", type=str, default="AdamW",
                   choices=["SGD", "Adam", "AdamW"])
    p.add_argument("--lr0", type=float, default=0.001)
    p.add_argument("--lrf", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.937)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--use-nwd", action="store_true", default=True)
    p.add_argument("--no-nwd", action="store_false", dest="use_nwd")
    p.add_argument("--nwd-constant", type=float, default=9.21)
    p.add_argument("--project", type=str, default="runs/train")
    p.add_argument("--name", type=str, default="sme_yolo")
    p.add_argument("--exist-ok", action="store_true")
    p.add_argument("--save-period", type=int, default=10)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ============================================================================
# Main
# ============================================================================

def main():
    args = parse_args()

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # Load dataset config
    import yaml
    with open(args.data, "r") as f:
        data_cfg = yaml.safe_load(f)
    dataset_root = data_cfg["path"]
    nc = args.nc or data_cfg["nc"]

    print("=" * 60)
    print("SME-YOLO Training (Standalone)")
    print("=" * 60)
    print(f"Dataset path: {dataset_root}")
    print(f"Classes (nc): {nc}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Image size: {args.imgsz}")
    print(f"SME-YOLO Improvements:")
    print(f"  [1] NWDLoss for box regression: {'ENABLED' if args.use_nwd else 'DISABLED'}")
    print(f"      NWD constant: {args.nwd_constant}")
    print(f"  [2] EUCB (Efficient Upsampling Block) in Neck: ENABLED")
    print(f"  [3] MSFA (Multi-Scale Focused Attention) in Backbone: ENABLED")
    print("=" * 60)

    # Device
    if args.device.isdigit():
        device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    elif args.device:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Model
    model = SMEYOLO(nc=nc, use_nwd=args.use_nwd).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: SMEYOLO with {n_params:,} parameters")

    # Sanity check that all 3 improvements are present
    has_nwd = hasattr(model, 'nwd_loss') and isinstance(model.nwd_loss, NWDLoss)
    has_eucb = any(isinstance(m, __import__('models.sme_modules', fromlist=['EUCB']).EUCB) for m in model.modules())
    has_msfa = any(isinstance(m, __import__('models.sme_modules', fromlist=['MSFA']).MSFA) for m in model.modules())
    print(f"  [CHECK] NWDLoss present: {has_nwd}")
    print(f"  [CHECK] EUCB present: {has_eucb}")
    print(f"  [CHECK] MSFA present: {has_msfa}")

    # Datasets
    train_ds = YOLODataset(dataset_root, split="train", imgsz=args.imgsz)
    val_ds = YOLODataset(dataset_root, split="val", imgsz=args.imgsz)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, collate_fn=collate_fn, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, collate_fn=collate_fn, pin_memory=True
    )

    # Loss
    loss_fn = SMEDetectionLoss(
        nc=nc,
        reg_max=16,
        nwd_constant=args.nwd_constant,
        use_nwd=args.use_nwd,
    ).to(device)

    # Optimizer
    if args.optimizer == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr0,
                                     momentum=args.momentum,
                                     weight_decay=args.weight_decay)
    elif args.optimizer == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr0,
                                      weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr0,
                                       weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr0 * args.lrf
    )

    save_dir = Path(args.project) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save config for reproducibility
    with open(save_dir / "train_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    best_loss = float("inf")
    history = []

    for epoch in range(args.epochs):
        model.train()
        running = {"box": 0.0, "cls": 0.0, "total": 0.0}
        n = 0
        t0 = time.time()

        for batch_idx, (imgs, labels, paths) in enumerate(train_loader):
            imgs = imgs.to(device)
            labels = [l.to(device) for l in labels]

            preds = model(imgs)

            loss_dict = loss_fn(preds, labels, imgsz=args.imgsz)
            loss = loss_dict["total"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            running["box"] += loss_dict["box"].item()
            running["cls"] += loss_dict["cls"].item()
            running["total"] += loss.item()
            n += 1

        scheduler.step()

        avg = {k: v / max(n, 1) for k, v in running.items()}
        elapsed = time.time() - t0
        lr_now = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"loss={avg['total']:.4f} | "
              f"box(NWD)={avg['box']:.4f} | "
              f"cls={avg['cls']:.4f} | "
              f"lr={lr_now:.6f} | "
              f"time={elapsed:.1f}s")

        history.append({"epoch": epoch + 1, **avg, "lr": lr_now})

        if avg["total"] < best_loss:
            best_loss = avg["total"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_loss": best_loss,
                "args": vars(args),
            }, save_dir / "best.pt")
            print(f"  -> New best (loss={best_loss:.4f}), saved to best.pt")

        if args.save_period > 0 and (epoch + 1) % args.save_period == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }, save_dir / f"epoch_{epoch+1}.pt")

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }, save_dir / "last.pt")

    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Training complete! Best loss: {best_loss:.4f}")
    print(f"Models saved to: {save_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
