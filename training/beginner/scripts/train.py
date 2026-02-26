from ultralytics import YOLO
import os
import argparse
import torch

def train_housekeeper_bee(version='v1', resume_from=None):
    """
    Train housekeeper bee vision custom model
    
    Args:
        version: Version name (v1, v2, v3...)
        resume_from: Path to previous model (None = start from COCO)
    """
    
    # Check device
    if torch.backends.mps.is_available():
        device = 'mps'
        print("✓ Using Apple Silicon GPU (MPS)")
    else:
        device = 'cpu'
        print("⚠ Using CPU (slower)")

    # Choose starting point
    if resume_from and os.path.exists(resume_from):
        print(f"✓ Resuming from: {resume_from}")
        model = YOLO(resume_from)  # Your previous model
        epochs = 30  # Fewer epochs for fine-tuning
    else:
        print("✓ Starting from COCO pretrained weights")
        model = YOLO('yolov8n.pt')  # COCO pretrained
        epochs = 50  # More epochs for initial training
    
    # Train
    results = model.train(
        data=f'../datasets/{version}/data.yaml',
        epochs=epochs,
        imgsz=640,
        batch=16,
        device=device,
        project='housekeeper-bee-vision',
        name=version,
        pretrained=True,
        save=True,               # Save checkpoints

        # Augmentation (recommended for small datasets)
        # hsv_h=0.015,
        # hsv_s=0.7,
        # hsv_v=0.4,
        # degrees=10.0,
        # translate=0.1,
        # scale=0.5,
        # shear=0.0,
        # perspective=0.0,
        # flipud=0.0,
        # fliplr=0.5,
        # mosaic=1.0,
        # mixup=0.0,        
    )
    
    print(f"\n✓ Training complete!")
    print(f"Best model: runs/housekeeper-bee-vision/{version}/weights/best.pt")
    
    return results

# Usage:
# First training
# train_cable_detector(version='v1', resume_from=None)

# Add more data
#train_cable_detector(version='v2', resume_from='runs/housekeeper-bee-vision/v1/weights/best.pt')

# Add new classes
#train_cable_detector(version='v3', resume_from='runs/housekeeper-bee-vision/v2/weights/best.pt')

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train Housekeeper Bee Vision model")
    parser.add_argument('--version', type=str, default='v1', help='Version name (v1, v2, v3...)')
    parser.add_argument('--resume_from', type=str, default=None, help='Path to previous model')

    return parser.parse_args()

# In your main function or at the end of your script, parse arguments:
# python train.py --version v1 --resume_from None
if __name__ == "__main__":
    args = parse_arguments()
    train_housekeeper_bee(version=args.version, resume_from=args.resume_from)




