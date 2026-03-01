#!/usr/bin/env python3
"""
Train YOLO to recognize custom objects.

Step 1: Capture training images
Step 2: Train YOLO on captured data

Usage:
    # Step 1: Capture images (aim for 50-200 images)
    python train_yolo_custom.py --capture --object cup --num_images 100
    
    # Step 2: Train YOLO
    python train_yolo_custom.py --train --object cup --epochs 50
    
    # Step 3: Use your trained model
    python live_tracking.py --object cup --yolo_model runs/detect/cup_yolo/weights/best.pt
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:
    print("pyrealsense2 not found. Install: pip install pyrealsense2")
    sys.exit(1)


def capture_training_images(object_name, num_images, output_dir, width=640, height=480, fps=30):
    """
    Capture training images from RealSense camera with bounding box annotations.
    
    Args:
        object_name: Name of the object class
        num_images: Number of images to capture
        output_dir: Output directory for dataset
        width: Camera width
        height: Camera height
        fps: Camera FPS
    """
    # Create dataset directories
    dataset_dir = Path(output_dir) / object_name
    images_dir = dataset_dir / "images" / "train"
    labels_dir = dataset_dir / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline.start(config)
    
    print(f"\n{'='*60}")
    print(f"YOLO Training Data Capture")
    print(f"{'='*60}")
    print(f"Object: {object_name}")
    print(f"Target: {num_images} images")
    print(f"Output: {dataset_dir}")
    print(f"\nControls:")
    print(f"  - Press 'c' to capture current frame")
    print(f"  - Press 'a' to auto-capture (every 0.5s)")
    print(f"  - Press 's' to stop auto-capture")
    print(f"  - Press 'q' to quit")
    print(f"\nAfter pressing 'c', draw a bounding box around the object.")
    print(f"{'='*60}\n")
    
    captured = 0
    auto_capture = False
    last_capture_time = 0
    bbox = None
    
    try:
        while captured < num_images:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            
            color_bgr = np.asanyarray(color_frame.get_data())
            display = color_bgr.copy()
            
            # Draw current bbox if set
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add HUD
            cv2.putText(display, f"Captured: {captured}/{num_images}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            mode_text = "AUTO-CAPTURE ON" if auto_capture else "Press 'c' to capture"
            color = (0, 255, 0) if auto_capture else (0, 255, 255)
            cv2.putText(display, mode_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(display, f"Object: {object_name}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow("Capture Training Data", display)
            
            # Auto-capture
            if auto_capture and bbox is not None:
                if time.time() - last_capture_time > 0.5:  # Every 0.5 seconds
                    # Save image
                    img_path = images_dir / f"{object_name}_{captured:04d}.jpg"
                    cv2.imwrite(str(img_path), color_bgr)
                    
                    # Save YOLO format label
                    # YOLO format: class_id x_center y_center width height (normalized 0-1)
                    x1, y1, x2, y2 = bbox
                    x_center = ((x1 + x2) / 2) / width
                    y_center = ((y1 + y2) / 2) / height
                    w = (x2 - x1) / width
                    h = (y2 - y1) / height
                    
                    label_path = labels_dir / f"{object_name}_{captured:04d}.txt"
                    with open(label_path, 'w') as f:
                        f.write(f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
                    
                    captured += 1
                    last_capture_time = time.time()
                    print(f"Captured {captured}/{num_images}")
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('c'):
                # Manual capture - draw bounding box
                print("Draw bounding box around the object...")
                roi = cv2.selectROI("Capture Training Data", color_bgr, fromCenter=False)
                cv2.destroyWindow("Capture Training Data")
                
                if roi[2] > 0 and roi[3] > 0:
                    x, y, w, h = map(int, roi)
                    bbox = (x, y, x + w, y + h)
                    
                    # Save image
                    img_path = images_dir / f"{object_name}_{captured:04d}.jpg"
                    cv2.imwrite(str(img_path), color_bgr)
                    
                    # Save YOLO format label
                    x_center = ((bbox[0] + bbox[2]) / 2) / width
                    y_center = ((bbox[1] + bbox[3]) / 2) / height
                    w_norm = (bbox[2] - bbox[0]) / width
                    h_norm = (bbox[3] - bbox[1]) / height
                    
                    label_path = labels_dir / f"{object_name}_{captured:04d}.txt"
                    with open(label_path, 'w') as f:
                        f.write(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
                    
                    captured += 1
                    print(f"Captured {captured}/{num_images}")
            elif key == ord('a'):
                if bbox is not None:
                    auto_capture = True
                    print("Auto-capture enabled")
                else:
                    print("Draw a bounding box first (press 'c')")
            elif key == ord('s'):
                auto_capture = False
                print("Auto-capture disabled")
    
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    
    print(f"\nCapture complete! {captured} images saved to {dataset_dir}")
    
    # Create dataset YAML
    yaml_content = f"""# YOLO Dataset Config for {object_name}
path: {dataset_dir.absolute()}
train: images/train
val: images/train  # Using same for simplicity, ideally split 80/20

names:
  0: {object_name}

nc: 1
"""
    yaml_path = dataset_dir / "dataset.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"Dataset config saved to {yaml_path}")
    return dataset_dir


def train_yolo(object_name, dataset_dir, epochs=50, model_size="n"):
    """
    Train YOLO on custom dataset.
    
    Args:
        object_name: Name of the object class
        dataset_dir: Path to dataset directory
        epochs: Number of training epochs
        model_size: YOLO model size (n=nano, s=small, m=medium)
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics not found. Install: pip install ultralytics")
        sys.exit(1)
    
    dataset_dir = Path(dataset_dir)
    yaml_path = dataset_dir / "dataset.yaml"
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    
    # Check if images and labels exist
    if not images_dir.exists():
        print(f"Images directory not found: {images_dir}")
        print("Run capture first: python capture_images.py --object <name>")
        sys.exit(1)
    
    if not labels_dir.exists():
        print(f"Labels directory not found: {labels_dir}")
        print("Run labeling first: python label_images.py --object <name>")
        sys.exit(1)
    
    # Count images and labels
    num_images = len(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    num_labels = len(list(labels_dir.glob("*.txt")))
    
    if num_images == 0:
        print(f"No images found in {images_dir}")
        sys.exit(1)
    
    if num_labels == 0:
        print(f"No labels found in {labels_dir}")
        print("Run labeling first: python label_images.py --object <name>")
        sys.exit(1)
    
    print(f"Found {num_images} images, {num_labels} labels")
    
    # Auto-create dataset.yaml if not exists
    if not yaml_path.exists():
        print(f"Creating dataset config: {yaml_path}")
        yaml_content = f"""# YOLO Dataset Config for {object_name}
path: {dataset_dir.absolute()}
train: images
val: images

names:
  0: {object_name}

nc: 1
"""
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)
        print(f"Created {yaml_path}")
    
    print(f"\n{'='*60}")
    print(f"Training YOLO for: {object_name}")
    print(f"{'='*60}")
    print(f"Dataset: {yaml_path}")
    print(f"Epochs: {epochs}")
    print(f"Model: yolov8{model_size}.pt")
    print(f"{'='*60}\n")
    
    # Load pretrained model
    model = YOLO(f"yolov8{model_size}.pt")
    
    # Train
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=640,
        batch=16,
        name=f"{object_name}_yolo",
        patience=10,  # Early stopping
        save=True,
        plots=True,
    )
    
    # Get best model path
    best_model = Path("runs/detect") / f"{object_name}_yolo" / "weights" / "best.pt"
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best model: {best_model}")
    print(f"\nTo use your trained model:")
    print(f"  python live_tracking.py --object {object_name} --yolo_model {best_model}")
    print(f"{'='*60}")
    
    return best_model


def main():
    parser = argparse.ArgumentParser(description="Train YOLO for custom objects")
    parser.add_argument("--capture", action="store_true", help="Capture training images")
    parser.add_argument("--train", action="store_true", help="Train YOLO model")
    parser.add_argument("--object", type=str, required=True, help="Object name (e.g., cup)")
    parser.add_argument("--num_images", type=int, default=100, help="Number of images to capture")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--output_dir", type=str, default="yolo_datasets", help="Output directory")
    parser.add_argument("--model_size", type=str, default="n", choices=["n", "s", "m", "l"], 
                       help="YOLO model size (n=nano, s=small, m=medium, l=large)")
    args = parser.parse_args()
    
    if not args.capture and not args.train:
        print("Specify --capture or --train (or both)")
        parser.print_help()
        sys.exit(1)
    
    dataset_dir = Path(args.output_dir) / args.object
    
    if args.capture:
        capture_training_images(
            object_name=args.object,
            num_images=args.num_images,
            output_dir=args.output_dir,
        )
    
    if args.train:
        train_yolo(
            object_name=args.object,
            dataset_dir=dataset_dir,
            epochs=args.epochs,
            model_size=args.model_size,
        )


if __name__ == "__main__":
    main()

