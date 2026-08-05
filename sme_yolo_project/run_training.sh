#!/bin/bash
# SME-YOLO Training Script for PKU-Market-PCB Dataset
# Usage: bash run_training.sh

# Activate conda environment
source /media/zhuyang/E/ana/etc/profile.d/conda.sh
conda activate yolo11_env

# Set project directory
cd /media/zhuyang/E/proj2/yolov11/sme_yolo_project

echo "=================================================="
echo "SME-YOLO Training for PCB Surface Defect Detection"
echo "=================================================="
echo ""
echo "Configuration:"
echo "  - Dataset: PKU-Market-PCB (6 classes)"
echo "  - Model: SME-YOLO (YOLOv11n + NWDLoss + EUCB + MSFA)"
echo "  - Epochs: 100"
echo "  - Batch Size: 16"
echo "  - Image Size: 640"
echo "  - Optimizer: AdamW"
echo ""

# Check if dataset exists
if [ ! -d "dataset/images/train" ]; then
    echo "Warning: Dataset not found. Running conversion first..."
    python utils/convert_voc_to_yolo.py
    
    if [ $? -ne 0 ]; then
        echo "Error: Dataset conversion failed!"
        exit 1
    fi
    echo "Dataset conversion completed."
    echo ""
fi

# Check CUDA availability
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Information:"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
    echo ""
fi

# Start training with SME-YOLO standalone (NWDLoss + EUCB + MSFA all enabled)
python utils/train_sme_yolo.py \
    --data configs/pcb_dataset.yaml \
    --epochs 100 \
    --batch-size 16 \
    --imgsz 640 \
    --use-nwd \
    --nwd-constant 9.21 \
    --optimizer AdamW \
    --lr0 0.001 \
    --lrf 0.01 \
    --momentum 0.937 \
    --weight-decay 0.0005 \
    --device 0 \
    --workers 4 \
    --project runs/train \
    --name sme_yolo_pcb \
    --exist-ok \
    --save-period 10 \
    --verbose

echo ""
echo "=================================================="
echo "Training completed!"
echo "Results saved to: runs/train/sme_yolo_pcb/"
echo "=================================================="
