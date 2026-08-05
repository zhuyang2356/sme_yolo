#!/usr/bin/env python3
"""
VOC to YOLO Format Converter for PKU-Market-PCB Dataset.

This script converts VOC XML annotations to YOLO txt format for object detection training.
"""

import os
import shutil
import random
from pathlib import Path
import xml.etree.ElementTree as ET


# Class mapping for PKU-Market-PCB dataset
CLASS_MAPPING = {
    'missing_hole': 0,
    'mouse_bite': 1,
    'open_circuit': 2,
    'short': 3,
    'spur': 4,
    'spurious_copper': 5
}

# Dataset paths
PKU_PCB_ROOT = Path('/media/zhuyang/E/proj2/yolov11/PKU_PCB_DATASET')
IMAGES_DIR = PKU_PCB_ROOT / 'images'
ANNOTATIONS_DIR = PKU_PCB_ROOT / 'Annotations'

# Output paths
OUTPUT_ROOT = Path('/media/zhuyang/E/proj2/yolov11/sme_yolo_project/dataset')


def parse_voc_xml(xml_path: Path, image_width: int, image_height: int):
    """
    Parse VOC XML annotation file and convert to YOLO format.

    Args:
        xml_path: Path to XML file
        image_width: Image width in pixels
        image_height: Image height in pixels

    Returns:
        List of YOLO format annotations [(class_id, x_center, y_center, width, height), ...]
    """
    yolo_annotations = []

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name not in CLASS_MAPPING:
                print(f"Warning: Unknown class '{class_name}' in {xml_path}")
                continue

            class_id = CLASS_MAPPING[class_name]
            bbox = obj.find('bndbox')

            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)

            # Convert to YOLO format (normalized to [0, 1])
            x_center = ((xmin + xmax) / 2) / image_width
            y_center = ((ymin + ymax) / 2) / image_height
            width = (xmax - xmin) / image_width
            height = (ymax - ymin) / image_height

            yolo_annotations.append((class_id, x_center, y_center, width, height))

    except Exception as e:
        print(f"Error parsing {xml_path}: {e}")

    return yolo_annotations


def get_image_dimensions(image_path: Path):
    """Get image dimensions from file."""
    try:
        from PIL import Image
        with Image.open(image_path) as img:
            return img.width, img.height
    except ImportError:
        try:
            import cv2
            img = cv2.imread(str(image_path))
            if img is not None:
                return img.shape[1], img.shape[0]  # width, height
        except ImportError:
            pass

    # Fallback: read from XML
    xml_path = ANNOTATIONS_DIR / image_path.parent.name / f"{image_path.stem}.xml"
    if xml_path.exists():
        tree = ET.parse(xml_path)
        root = tree.getroot()
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        return width, height

    return 640, 480  # Default fallback


def convert_category(category: str, output_root: Path, split: dict):
    """
    Convert a single category of VOC annotations to YOLO format.

    Args:
        category: Category name (e.g., 'Missing_hole')
        output_root: Output dataset root directory
        split: Dictionary with 'train', 'val', 'test' file lists
    """
    image_dir = IMAGES_DIR / category
    annotation_dir = ANNOTATIONS_DIR / category

    if not image_dir.exists():
        print(f"Warning: Image directory not found: {image_dir}")
        return

    # Find all image files
    image_files = sorted([f for f in image_dir.glob('*.jpg')])

    for image_path in image_files:
        xml_path = annotation_dir / f"{image_path.stem}.xml"
        if not xml_path.exists():
            print(f"Warning: No annotation found for {image_path}")
            continue

        # Get image dimensions
        width, height = get_image_dimensions(image_path)

        # Parse and convert annotations
        yolo_annotations = parse_voc_xml(xml_path, width, height)

        # Determine which split this image belongs to
        if str(image_path.name) in split['train']:
            split_name = 'train'
        elif str(image_path.name) in split['val']:
            split_name = 'val'
        else:
            split_name = 'test'

        # Create output directories
        output_image_dir = output_root / 'images' / split_name
        output_label_dir = output_root / 'labels' / split_name
        output_image_dir.mkdir(parents=True, exist_ok=True)
        output_label_dir.mkdir(parents=True, exist_ok=True)

        # Copy image to output directory
        dest_image_path = output_image_dir / image_path.name
        if not dest_image_path.exists():
            shutil.copy(image_path, dest_image_path)

        # Write YOLO format annotations
        label_path = output_label_dir / f"{image_path.stem}.txt"
        with open(label_path, 'w') as f:
            for ann in yolo_annotations:
                f.write(f"{ann[0]} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}\n")


def create_dataset_yaml(output_root: Path):
    """Create the YOLO dataset configuration YAML file."""
    yaml_content = f"""# PKU-Market-PCB Dataset Configuration for YOLO
# Dataset for PCB surface defect detection

path: {output_root.absolute()}
train: images/train
val: images/val
test: images/test

nc: 6
names:
  0: missing_hole
  1: mouse_bite
  2: open_circuit
  3: short
  4: spur
  5: spurious_copper
"""

    yaml_path = output_root.parent / 'configs' / 'pcb_dataset.yaml'
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"Created dataset config: {yaml_path}")
    return yaml_path


def create_train_val_test_split():
    """
    Create train/val/test split for the dataset.
    Uses 70/15/15 split ratio.
    """
    all_images = []

    # Collect all images from all categories
    for category in IMAGES_DIR.iterdir():
        if category.is_dir():
            images = [f.name for f in category.glob('*.jpg')]
            for img in images:
                all_images.append((category.name, img))

    # Shuffle and split
    random.seed(42)
    random.shuffle(all_images)

    total = len(all_images)
    train_count = int(total * 0.7)
    val_count = int(total * 0.15)

    # Use only filename as key for easy matching
    train_images = set(img for _, img in all_images[:train_count])
    val_images = set(img for _, img in all_images[train_count:train_count + val_count])
    test_images = set(img for _, img in all_images[train_count + val_count:])

    print(f"Dataset split: {len(train_images)} train, {len(val_images)} val, {len(test_images)} test")

    return {
        'train': train_images,
        'val': val_images,
        'test': test_images
    }


def main():
    """Main function to convert VOC annotations to YOLO format."""
    print("=" * 60)
    print("VOC to YOLO Format Converter for PKU-Market-PCB Dataset")
    print("=" * 60)

    # Create output directory structure
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Create train/val/test split
    print("\nCreating train/val/test split...")
    split = create_train_val_test_split()

    # Convert each category
    print("\nConverting annotations...")
    for category in IMAGES_DIR.iterdir():
        if category.is_dir():
            print(f"  Processing category: {category.name}")
            convert_category(category.name, OUTPUT_ROOT, split)

    # Create dataset YAML configuration
    print("\nCreating dataset configuration file...")
    yaml_path = create_dataset_yaml(OUTPUT_ROOT)

    # Print summary
    print("\n" + "=" * 60)
    print("Conversion Complete!")
    print("=" * 60)
    print(f"\nOutput directory: {OUTPUT_ROOT}")
    print(f"Dataset config: {yaml_path}")

    # Count files
    train_images = len(list((OUTPUT_ROOT / 'images' / 'train').glob('*.jpg')))
    val_images = len(list((OUTPUT_ROOT / 'images' / 'val').glob('*.jpg')))
    test_images = len(list((OUTPUT_ROOT / 'images' / 'test').glob('*.jpg')))

    print(f"\nDataset statistics:")
    print(f"  Train images: {train_images}")
    print(f"  Val images: {val_images}")
    print(f"  Test images: {test_images}")
    print(f"  Total: {train_images + val_images + test_images}")


if __name__ == '__main__':
    main()
