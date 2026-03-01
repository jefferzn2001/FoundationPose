#!/usr/bin/env python3
"""
Auto-capture images from RealSense camera for YOLO training.

Usage:
    python capture_images.py --object cup --num_images 100
    
Just move the object around - images capture automatically every second!
"""

import argparse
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


def main():
    parser = argparse.ArgumentParser(description="Auto-capture images for YOLO training")
    parser.add_argument("--object", type=str, required=True, help="Object name")
    parser.add_argument("--num_images", type=int, default=100, help="Number of images")
    parser.add_argument("--interval", type=float, default=1.0, help="Capture interval in seconds")
    parser.add_argument("--output_dir", type=str, default="yolo_datasets", help="Output directory")
    parser.add_argument("--width", type=int, default=640, help="Camera width")
    parser.add_argument("--height", type=int, default=480, help="Camera height")
    parser.add_argument("--no-flip", action="store_true", help="Don't flip image")
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir) / args.object / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, 30)
    pipeline.start(config)
    
    print(f"\n{'='*60}")
    print(f"AUTO-CAPTURE for YOLO Training")
    print(f"{'='*60}")
    print(f"Object: {args.object}")
    print(f"Target: {args.num_images} images")
    print(f"Interval: {args.interval}s")
    print(f"Output: {output_dir}")
    print(f"\nJust move the object around!")
    print(f"Images capture automatically every {args.interval} second(s)")
    print(f"\nControls:")
    print(f"  'p' - Pause/Resume")
    print(f"  'q' - Quit")
    print(f"{'='*60}\n")
    
    captured = 0
    paused = False
    last_capture_time = time.time()
    countdown = args.interval
    
    try:
        while captured < args.num_images:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            
            img = np.asanyarray(color_frame.get_data())
            
            # Flip by default (camera upside-down)
            if not args.no_flip:
                img = cv2.flip(img, -1)
            
            display = img.copy()
            
            current_time = time.time()
            elapsed = current_time - last_capture_time
            countdown = max(0, args.interval - elapsed)
            
            # Auto-capture
            if not paused and elapsed >= args.interval:
                img_path = output_dir / f"{args.object}_{captured:04d}.jpg"
                cv2.imwrite(str(img_path), img)
                captured += 1
                last_capture_time = current_time
                print(f"📸 Captured {captured}/{args.num_images}")
                
                # Flash effect
                display = cv2.addWeighted(display, 0.5, np.ones_like(display) * 255, 0.5, 0)
            
            # HUD - big visible text
            # Progress bar
            progress = captured / args.num_images
            bar_width = 400
            cv2.rectangle(display, (10, 10), (10 + bar_width, 40), (50, 50, 50), -1)
            cv2.rectangle(display, (10, 10), (10 + int(bar_width * progress), 40), (0, 255, 0), -1)
            cv2.putText(display, f"{captured}/{args.num_images}", (bar_width // 2 - 30, 32),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Countdown
            if paused:
                cv2.putText(display, "PAUSED (press 'p' to resume)", (10, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                cv2.putText(display, f"Next capture in: {countdown:.1f}s", (10, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            cv2.putText(display, "Move object around! Different angles/distances", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Auto-Capture (press 'q' to quit)", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                if not paused:
                    last_capture_time = time.time()  # Reset timer on unpause
                print("PAUSED" if paused else "RESUMED")
    
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    
    print(f"\n{'='*60}")
    print(f"✅ Done! {captured} images saved to:")
    print(f"   {output_dir}")
    print(f"\nNext: Label the images:")
    print(f"   python label_images.py --object {args.object}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

