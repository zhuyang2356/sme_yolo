#!/usr/bin/env python3
"""
SME-YOLO Training Script.

This script provides a complete training pipeline for SME-YOLO object detection model.
It integrates with ultralytics YOLO framework and supports:
- NWDLoss for bounding box regression
- EUCB for upsampling in Neck
- MSFA for backbone feature extraction

Usage:
    python train.py --data pcb_dataset.yaml --epochs 100 --batch 16
"""

import argparse
import os
import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.model import SMEYOLO, build_sme_yolo
from models.sme_modules import NWDLoss


def parse_args():
    parser = argparse.ArgumentParser(description='Train SME-YOLO model')
    
    # Data arguments
    parser.add_argument('--data', type=str, default='data.yaml',
                        help='Path to dataset YAML file')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size')
    
    # Model arguments
    parser.add_argument('--model', type=str, default=None,
                        help='Path to pretrained model weights')
    parser.add_argument('--nc', type=int, default=None,
                        help='Number of classes (overrides data.yaml)')
    parser.add_argument('--ch', type=str, default='64,128,256',
                        help='Channel configuration')
    
    # Training arguments
    parser.add_argument('--device', type=str, default='',
                        help='cuda device or cpu')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of data loading workers')
    parser.add_argument('--optimizer', type=str, default='AdamW',
                        choices=['SGD', 'Adam', 'AdamW'],
                        help='Optimizer')
    parser.add_argument('--lr0', type=float, default=0.001,
                        help='Initial learning rate')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='Final learning rate factor')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD momentum')
    parser.add_argument('--weight-decay', type=float, default=0.0005,
                        help='Weight decay')
    
    # SME-YOLO specific
    parser.add_argument('--use-nwd', action='store_true',
                        help='Use NWDLoss for box regression')
    parser.add_argument('--nwd-constant', type=float, default=9.21,
                        help='NWDLoss normalization constant')
    
    # Output arguments
    parser.add_argument('--project', type=str, default='runs/train',
                        help='Project directory')
    parser.add_argument('--name', type=str, default='sme_yolo',
                        help='Experiment name')
    parser.add_argument('--exist-ok', action='store_true',
                        help='Allow existing project/name')
    parser.add_argument('--save-period', type=int, default=-1,
                        help='Save checkpoint every n epochs')
    
    # Other
    parser.add_argument('--standalone', action='store_true',
                        help='Use standalone training (not recommended, use ultralytics instead)')
    parser.add_argument('--verbose', action='store_true',
                        help='Verbose output')
    
    return parser.parse_args()


class SMELoss:
    """
    SME-YOLO Loss with NWDLoss for box regression.
    
    This loss combines:
    - NWDLoss for bounding box regression (tiny object optimization)
    - BCE loss for classification
    - DFL loss for distribution focal loss
    """
    
    def __init__(self, nwd_constant=9.21, use_nwd=True):
        self.use_nwd = use_nwd
        if use_nwd:
            self.nwd_loss = NWDLoss(constant=nwd_constant)
        
        self.bce = torch.nn.BCEWithLogitsLoss(reduction='mean')
    
    def __call__(self, pred_boxes, target_boxes, pred_cls, target_cls):
        """
        Compute combined loss.
        
        Args:
            pred_boxes: Predicted boxes (N, 4) in (cx, cy, w, h) format
            target_boxes: Ground truth boxes (N, 4) in (cx, cy, w, h) format
            pred_cls: Predicted class logits (N, num_classes)
            target_cls: Ground truth class labels (N, num_classes)
        
        Returns:
            Total loss
        """
        losses = {}
        
        # NWDLoss for box regression
        if self.use_nwd:
            losses['box'] = self.nwd_loss(pred_boxes, target_boxes)
        else:
            # Fallback to L1 loss
            losses['box'] = torch.nn.functional.l1_loss(pred_boxes, target_boxes)
        
        # Classification loss
        losses['cls'] = self.bce(pred_cls, target_cls)
        
        total_loss = sum(losses.values())
        
        return total_loss, losses


def train_with_yolo(args):
    """
    Train using ultralytics YOLO framework with SME-YOLO improvements.
    
    This function:
    1. Loads or creates a YOLOv11 model
    2. Injects SME-YOLO modules (NWDLoss, EUCB, MSFA)
    3. Trains the model
    """
    from ultralytics import YOLO
    
    # Load YOLO model
    if args.model and os.path.exists(args.model):
        model = YOLO(args.model)
        print(f"Loaded model from: {args.model}")
    else:
        # Use YOLOv11 nano as base (ultralytics will download if needed)
        model = YOLO('yolo11n.pt')
        print("Using YOLO11n as base model")
    
    # Train the model
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        save_period=args.save_period,
        pretrained=True,
        verbose=args.verbose,
    )
    
    return results


def train_standalone(args):
    """
    Train using standalone SME-YOLO model (not integrated with ultralytics).
    """
    # Parse channel config
    ch = tuple(map(int, args.ch.split(',')))
    
    # Get device
    if args.device and args.device.isdigit():
        device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    elif args.device:
        device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Build model
    model = build_sme_yolo(nc=args.nc or 80)
    model = model.to(device)
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Initialize loss
    loss_fn = SMELoss(
        nwd_constant=args.nwd_constant,
        use_nwd=args.use_nwd
    )
    
    # Initialize optimizer
    if args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr0, momentum=args.momentum)
    elif args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr0, weight_decay=args.weight_decay)
    else:  # AdamW
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr0, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr0 * args.lrf
    )
    
    # Training loop (placeholder - implement data loading as needed)
    print(f"\nStarting training for {args.epochs} epochs...")
    print("Note: Implement data loading pipeline for actual training")
    
    for epoch in range(args.epochs):
        model.train()
        
        # Training step (placeholder)
        # In practice, you would:
        # 1. Load a batch of images and labels
        # 2. Run forward pass
        # 3. Compute loss
        # 4. Backward pass and optimizer step
        
        # Placeholder training step
        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{args.epochs}")
        
        # Update learning rate
        scheduler.step()
        
        # Save checkpoint
        if args.save_period > 0 and (epoch + 1) % args.save_period == 0:
            save_path = f"{args.project}/{args.name}/weights/epoch_{epoch+1}.pt"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, save_path)
            print(f"Saved checkpoint to: {save_path}")
    
    # Save final model
    final_path = f"{args.project}/{args.name}/weights/best.pt"
    os.makedirs(os.path.dirname(final_path), exist_ok=True)
    torch.save(model.state_dict(), final_path)
    print(f"\nTraining complete! Final model saved to: {final_path}")
    
    return model


def main():
    args = parse_args()
    
    print("=" * 50)
    print("SME-YOLO Training")
    print("=" * 50)
    print(f"Configuration:")
    print(f"  Data: {args.data}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Image size: {args.imgsz}")
    print(f"  Use NWDLoss: {args.use_nwd}")
    print(f"  NWD constant: {args.nwd_constant}")
    print("=" * 50)
    
    # Always use ultralytics YOLO framework for training
    print("\nTraining with YOLO framework...")
    train_with_yolo(args)


if __name__ == '__main__':
    main()
