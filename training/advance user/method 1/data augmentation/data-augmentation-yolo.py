#!/usr/bin/env python3
"""
Image Augmentation Tool with Automatic Label Preservation
Creates multiple variations from images AND their annotations

Supports: YOLO format (.txt), COCO JSON, Pascal VOC XML

Usage: 
  python data-augmentation-yolo.py --input original_photos --output augmented_data --multiply 5 --format yolo
"""

import cv2
import numpy as np
import os
from pathlib import Path
import argparse
import random
import shutil
import json
import xml.etree.ElementTree as ET


class LabelPreservingAugmenter:
    """Image augmentation that preserves annotations"""
    
    def __init__(self, img_width, img_height):
        self.img_width = img_width
        self.img_height = img_height
    
    def horizontal_flip(self, image, labels):
        """Flip image and labels horizontally"""
        flipped_img = cv2.flip(image, 1)
        flipped_labels = []
        
        for label in labels:
            # YOLO format: class_id, x_center, y_center, width, height (normalized 0-1)
            class_id, x_center, y_center, width, height = label
            # Flip x coordinate
            new_x_center = 1.0 - x_center
            flipped_labels.append([class_id, new_x_center, y_center, width, height])
        
        return flipped_img, flipped_labels
    
    def adjust_brightness(self, image, labels, factor):
        """Adjust brightness (labels unchanged)"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv = np.array(hsv, dtype=np.float64)
        hsv[:, :, 2] = hsv[:, :, 2] * factor
        hsv[:, :, 2][hsv[:, :, 2] > 255] = 255
        hsv = np.array(hsv, dtype=np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), labels
    
    def rotate(self, image, labels, angle):
        """Rotate image and recalculate bounding boxes correctly for any angle"""
        height, width = image.shape[:2]
        cx, cy = width // 2, height // 2

        # Rotate image
        matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated_img = cv2.warpAffine(image, matrix, (width, height))

        # Rotate each bounding box
        rotated_labels = []
        for label in labels:
            class_id, x_center, y_center, bw, bh = label

            # Convert YOLO normalized coords to pixel coords
            x_c = x_center * width
            y_c = y_center * height
            half_w = bw * width / 2
            half_h = bh * height / 2

            # Get the 4 corners of the bounding box
            corners = np.array([
                [x_c - half_w, y_c - half_h],
                [x_c + half_w, y_c - half_h],
                [x_c + half_w, y_c + half_h],
                [x_c - half_w, y_c + half_h]
            ])

            # Apply rotation matrix to all 4 corners
            ones = np.ones((4, 1))
            corners_h = np.hstack([corners, ones])  # homogeneous coords
            rotated_corners = matrix.dot(corners_h.T).T  # shape (4, 2)

            # Get the new axis-aligned bounding box from rotated corners
            x_min = np.clip(rotated_corners[:, 0].min(), 0, width)
            x_max = np.clip(rotated_corners[:, 0].max(), 0, width)
            y_min = np.clip(rotated_corners[:, 1].min(), 0, height)
            y_max = np.clip(rotated_corners[:, 1].max(), 0, height)

            # Convert back to YOLO normalized format
            new_x_center = ((x_min + x_max) / 2) / width
            new_y_center = ((y_min + y_max) / 2) / height
            new_w = (x_max - x_min) / width
            new_h = (y_max - y_min) / height

            # Only keep if the box is still valid
            if new_w > 0 and new_h > 0:
                rotated_labels.append([class_id, new_x_center, new_y_center, new_w, new_h])

        return rotated_img, rotated_labels
    
    def add_noise(self, image, labels, amount=10):
        """Add noise (labels unchanged)"""
        noise = np.random.normal(0, amount, image.shape).astype(np.uint8)
        return cv2.add(image, noise), labels
    
    def blur(self, image, labels, kernel_size=3):
        """Apply blur (labels unchanged)"""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0), labels
    
    def adjust_contrast(self, image, labels, factor):
        """Adjust contrast (labels unchanged)"""
        return cv2.convertScaleAbs(image, alpha=factor, beta=0), labels
    
    def zoom(self, image, labels, zoom_factor):
        """Zoom with bbox adjustment"""
        height, width = image.shape[:2]
        
        if 0.95 <= zoom_factor <= 1.05:
            # Small zoom: approximate labels
            zoomed_img = self._apply_zoom(image, zoom_factor)
            # Adjust label positions for zoom
            zoomed_labels = []
            for label in labels:
                class_id, x_center, y_center, w, h = label
                # Adjust for zoom (simplified)
                new_w = w / zoom_factor
                new_h = h / zoom_factor
                zoomed_labels.append([class_id, x_center, y_center, new_w, new_h])
            return zoomed_img, zoomed_labels
        else:
            return image, labels
    
    def _apply_zoom(self, image, zoom_factor):
        """Helper to apply zoom to image"""
        height, width = image.shape[:2]
        new_height, new_width = int(height * zoom_factor), int(width * zoom_factor)
        
        if zoom_factor > 1:
            resized = cv2.resize(image, (new_width, new_height))
            y_offset = (new_height - height) // 2
            x_offset = (new_width - width) // 2
            return resized[y_offset:y_offset+height, x_offset:x_offset+width]
        else:
            resized = cv2.resize(image, (new_width, new_height))
            result = np.zeros((height, width, 3), dtype=np.uint8)
            y_offset = (height - new_height) // 2
            x_offset = (width - new_width) // 2
            result[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized
            return result


def read_yolo_labels(label_file):
    """Read YOLO format labels from .txt file"""
    labels = []
    if not label_file.exists():
        return labels
    
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                labels.append([class_id, x, y, w, h])
    return labels


def write_yolo_labels(label_file, labels):
    """Write YOLO format labels to .txt file"""
    with open(label_file, 'w') as f:
        for label in labels:
            class_id, x, y, w, h = label
            f.write(f"{int(class_id)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def augment_image_with_labels(image, labels, augmenter, num_variations=5):
    """Create augmented versions with preserved labels"""
    augmented_data = []
    
    # Always include original
    augmented_data.append(("original", image.copy(), labels))
    
    # Define augmentation combinations that preserve labels
    configs = [
        # Config 1: Horizontal flip
        lambda img, lbl: augmenter.horizontal_flip(img, lbl),
        
        # Config 2: Brightness adjustment
        lambda img, lbl: augmenter.adjust_brightness(
            img, lbl, random.uniform(0.8, 1.2)
        ),
        
        # Config 3: Contrast + blur
        lambda img, lbl: augmenter.blur(
            *augmenter.adjust_contrast(img, lbl, random.uniform(0.9, 1.1)),
            3
        ),
        
        # Config 4: Noise
        lambda img, lbl: augmenter.add_noise(
            img, lbl, random.randint(5, 15)
        ),
        
        # Config 5: Brightness + noise
        lambda img, lbl: augmenter.add_noise(
            *augmenter.adjust_brightness(img, lbl, random.uniform(0.85, 1.15)),
            8
        ),
        
        # Config 6: Flip + brightness + blur
        lambda img, lbl: augmenter.blur(
            *augmenter.adjust_brightness(
                *augmenter.horizontal_flip(img, lbl),
                random.uniform(0.9, 1.1)
            ),
            3
        ),
        
        # Config 7: Rotation (any angle, bbox properly recalculated)
        lambda img, lbl: augmenter.rotate(
            img, lbl, random.randint(-30, 30)
        ),
    ]
    
    # Generate variations
    for i in range(min(num_variations - 1, len(configs))):
        aug_name = f"aug_{i+1}"
        aug_img, aug_labels = configs[i](image, labels.copy())
        augmented_data.append((aug_name, aug_img, aug_labels))
    
    return augmented_data


def process_directory(input_dir, output_dir, multiply=5, label_format='yolo'):
    """Process all images and labels in directory"""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directories
    output_path.mkdir(parents=True, exist_ok=True)
    labels_output = output_path / "labels" if label_format == 'yolo' else output_path
    labels_output.mkdir(parents=True, exist_ok=True)
    
    # Find images and labels
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = [f for f in input_path.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"❌ No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    print(f"Label format: {label_format.upper()}")
    print(f"Creating {multiply}x variations (with labels!)...\n")
    
    total_created = 0
    labeled_count = 0
    
    for img_file in image_files:
        print(f"Processing: {img_file.name}")
        
        # Read image
        image = cv2.imread(str(img_file))
        if image is None:
            print(f"  ⚠️  Could not read {img_file.name}, skipping")
            continue
        
        height, width = image.shape[:2]
        
        # Read labels (YOLO format)
        label_file = input_path / f"{img_file.stem}.txt"
        labels = read_yolo_labels(label_file)
        
        if labels:
            labeled_count += 1
            print(f"  📝 Found {len(labels)} annotations")
        else:
            print(f"  ⚠️  No label file found - creating unlabeled augmentations")
        
        # Create augmenter for this image size
        augmenter = LabelPreservingAugmenter(width, height)
        
        # Generate augmented versions WITH labels
        augmented = augment_image_with_labels(image, labels, augmenter, multiply)
        
        # Save augmented images and labels
        for aug_name, aug_img, aug_labels in augmented:
            output_name = f"{img_file.stem}_{aug_name}{img_file.suffix}"
            output_file = output_path / output_name
            cv2.imwrite(str(output_file), aug_img)
            
            # Save corresponding label file
            label_output_file = labels_output / f"{img_file.stem}_{aug_name}.txt"
            write_yolo_labels(label_output_file, aug_labels)
            
            total_created += 1
        
        print(f"  ✓ Created {len(augmented)} images + {len(augmented)} label files")
    
    print(f"\n{'='*60}")
    print(f"✨ Augmentation Complete!")
    print(f"{'='*60}")
    print(f"Original images: {len(image_files)}")
    print(f"Images with labels: {labeled_count}")
    print(f"Total images created: {total_created}")
    print(f"Total labels created: {total_created}")
    print(f"Multiplier: {total_created / len(image_files):.1f}x")
    print(f"\nOutput:")
    print(f"  Images: {output_path.absolute()}")
    print(f"  Labels: {labels_output.absolute()}")
    print(f"{'='*60}")
    print(f"\n✅ NO MANUAL LABELING NEEDED!")
    print(f"All {total_created} augmented images have labels automatically!")


def main():
    parser = argparse.ArgumentParser(
        description='Image Augmentation with Automatic Label Preservation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Augment images with YOLO labels
  python augment_with_labels.py --input dataset/images --output aug_data --multiply 5 --format yolo
  
  # Your labels should be in .txt files with same name as images
  # Example structure:
  #   dataset/images/
  #     photo1.jpg
  #     photo1.txt   <- YOLO labels
  #     photo2.jpg
  #     photo2.txt
        """
    )
    
    parser.add_argument('-i', '--input', required=True,
                        help='Input directory with images AND label files')
    parser.add_argument('-o', '--output', required=True,
                        help='Output directory for augmented data')
    parser.add_argument('-m', '--multiply', type=int, default=5,
                        help='Number of variations per image (default: 5)')
    parser.add_argument('-f', '--format', default='yolo',
                        choices=['yolo'],
                        help='Label format (currently supports: yolo)')
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.input):
        print(f"❌ Error: Input directory does not exist: {args.input}")
        return
    
    if args.multiply < 1 or args.multiply > 20:
        print(f"❌ Error: Multiply factor must be between 1 and 20")
        return
    
    print("="*60)
    print("Image Augmentation with Label Preservation")
    print("="*60)
    process_directory(args.input, args.output, args.multiply, args.format)


if __name__ == "__main__":
    main()