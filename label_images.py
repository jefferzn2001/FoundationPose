#!/usr/bin/env python3
"""
Simple image labeling tool for YOLO training.

Just draw a box around the object - no class names needed!
Automatically cycles to next image.

Usage:
    python label_images.py --object cup
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


# Global variables for drawing
drawing = False
ix, iy = -1, -1
bbox = None
current_img = None


def draw_rectangle(event, x, y, flags, param):
    """Mouse callback for drawing bounding box."""
    global ix, iy, drawing, bbox, current_img
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        bbox = None
    
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            # Show preview rectangle
            img_copy = current_img.copy()
            cv2.rectangle(img_copy, (ix, iy), (x, y), (0, 255, 0), 2)
            cv2.imshow("Label (draw box, press SPACE for next)", img_copy)
    
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        # Ensure coordinates are in correct order
        x1, x2 = min(ix, x), max(ix, x)
        y1, y2 = min(iy, y), max(iy, y)
        if x2 - x1 > 5 and y2 - y1 > 5:  # Minimum size
            bbox = (x1, y1, x2, y2)


def main():
    global current_img, bbox
    
    parser = argparse.ArgumentParser(description="Label images for YOLO training")
    parser.add_argument("--object", type=str, required=True, help="Object name")
    parser.add_argument("--input_dir", type=str, default="yolo_datasets", help="Input directory")
    args = parser.parse_args()
    
    # Find images
    images_dir = Path(args.input_dir) / args.object / "images"
    labels_dir = Path(args.input_dir) / args.object / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    if not images_dir.exists():
        print(f"Images directory not found: {images_dir}")
        print(f"Run capture first: python capture_images.py --object {args.object}")
        sys.exit(1)
    
    image_files = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    
    if not image_files:
        print(f"No images found in {images_dir}")
        sys.exit(1)
    
    # Check which images already have labels
    labeled = []
    unlabeled = []
    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            labeled.append(img_path)
        else:
            unlabeled.append(img_path)
    
    print(f"\n{'='*60}")
    print(f"YOLO Image Labeling Tool")
    print(f"{'='*60}")
    print(f"Object: {args.object}")
    print(f"Images: {len(image_files)} total")
    print(f"  - Already labeled: {len(labeled)}")
    print(f"  - Need labeling: {len(unlabeled)}")
    print(f"\nControls:")
    print(f"  Mouse   - Draw bounding box")
    print(f"  SPACE   - Save & next image")
    print(f"  's'     - Skip (no object visible)")
    print(f"  'r'     - Redo (clear current box)")
    print(f"  'b'     - Go back to previous image")
    print(f"  'q'     - Quit")
    print(f"{'='*60}\n")
    
    # Start with unlabeled images, then labeled ones
    all_images = unlabeled + labeled
    if not all_images:
        print("No images to label!")
        sys.exit(0)
    
    cv2.namedWindow("Label (draw box, press SPACE for next)")
    cv2.setMouseCallback("Label (draw box, press SPACE for next)", draw_rectangle)
    
    idx = 0
    
    while idx < len(all_images):
        img_path = all_images[idx]
        label_path = labels_dir / f"{img_path.stem}.txt"
        
        # Load image
        current_img = cv2.imread(str(img_path))
        if current_img is None:
            print(f"Failed to load: {img_path}")
            idx += 1
            continue
        
        h, w = current_img.shape[:2]
        bbox = None
        
        # Load existing label if present
        existing_bbox = None
        if label_path.exists():
            with open(label_path, 'r') as f:
                line = f.readline().strip()
                if line:
                    parts = line.split()
                    if len(parts) == 5:
                        _, xc, yc, bw, bh = map(float, parts)
                        x1 = int((xc - bw/2) * w)
                        y1 = int((yc - bh/2) * h)
                        x2 = int((xc + bw/2) * w)
                        y2 = int((yc + bh/2) * h)
                        existing_bbox = (x1, y1, x2, y2)
                        bbox = existing_bbox
        
        while True:
            display = current_img.copy()
            
            # Draw current/existing bbox
            if bbox is not None:
                cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # HUD
            status = "✓ LABELED" if label_path.exists() else "UNLABELED"
            color = (0, 255, 0) if label_path.exists() else (0, 255, 255)
            cv2.putText(display, f"[{idx+1}/{len(all_images)}] {img_path.name} - {status}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(display, "Draw box | SPACE=save+next | s=skip | r=redo | b=back | q=quit",
                       (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Label (draw box, press SPACE for next)", display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                cv2.destroyAllWindows()
                print(f"\nLabeling stopped. Progress saved.")
                return
            
            elif key == ord(' '):  # SPACE - Save and next
                if bbox is not None:
                    # Save YOLO format label
                    x1, y1, x2, y2 = bbox
                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    box_w = (x2 - x1) / w
                    box_h = (y2 - y1) / h
                    
                    with open(label_path, 'w') as f:
                        f.write(f"0 {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}\n")
                    
                    print(f"✓ Saved: {label_path.name}")
                idx += 1
                break
            
            elif key == ord('s'):  # Skip
                print(f"⏭ Skipped: {img_path.name}")
                idx += 1
                break
            
            elif key == ord('r'):  # Redo
                bbox = None
                print("Cleared box")
            
            elif key == ord('b'):  # Back
                if idx > 0:
                    idx -= 1
                break
    
    cv2.destroyAllWindows()
    
    # Count labeled
    labeled_count = sum(1 for img in image_files if (labels_dir / f"{img.stem}.txt").exists())
    
    print(f"\n{'='*60}")
    print(f"✅ Labeling complete!")
    print(f"   Labeled: {labeled_count}/{len(image_files)} images")
    print(f"\nNext: Train YOLO:")
    print(f"   python train_yolo_custom.py --train --object {args.object}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

