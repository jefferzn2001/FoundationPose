# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
Live FoundationPose tracking with an Intel RealSense camera.

Features
--------
- YOLO-powered automatic detection: Detects object by name and auto-initializes tracking.
- Preview mode (--preview): See YOLO detections without running FoundationPose.
- Optional SAM for precise segmentation (--use-sam).
- Single refinement for both init and tracking by default (tuned for speed).
- Works with any object in the `object/` folder.

Usage
-----
    conda activate foundationpose
    # Auto-detect and track (YOLO)
    python live_tracking.py --object can
    
    # Preview YOLO detections only
    python live_tracking.py --object can --preview
    
    # Use SAM for initialization instead of YOLO
    python live_tracking.py --object can --use-sam

Controls
--------
- `i` : manual init (SAM click or ROI if --use-sam, otherwise YOLO auto-detects)
- `r` : reset tracking (requires re-initialization)
- `q` or ESC : quit
"""

import argparse
import logging
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import trimesh
import torch

try:
    import pyrealsense2 as rs
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "pyrealsense2 not found. Install Intel RealSense SDK: pip install pyrealsense2"
    ) from exc

# YOLO import
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logging.warning("ultralytics not found. YOLO detection disabled.")

# SAM import (optional)
try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False

import nvdiffrast.torch as dr
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
from Utils import draw_posed_3d_box, draw_xyz_axis, set_logging_format, set_seed


# Object name to YOLO class mapping (COCO classes)
OBJECT_TO_YOLO_CLASS = {
    "can": ["bottle", "cup"],  # Try these COCO classes for "can"
    "cup": ["cup", "bowl"],
    "bottle": ["bottle"],
    "J": None,  # Custom object, no COCO class
    "HEX": None,
    "fg1": None,
    "white": None,
    "black": None,
}


def get_yolo_detection(yolo_model, color_bgr, object_name, conf_threshold=0.5):
    """
    Run YOLO detection and find the target object.
    
    Args:
        yolo_model: YOLO model instance
        color_bgr: BGR image from camera
        object_name: Name of object to detect (e.g., "can")
        conf_threshold: Confidence threshold for detection
        
    Returns:
        tuple: (bbox, mask, conf) or (None, None, None) if not found
               bbox is (x1, y1, x2, y2), mask is binary numpy array
    """
    # Get YOLO class names to look for
    target_classes = OBJECT_TO_YOLO_CLASS.get(object_name, [object_name])
    if target_classes is None:
        # Custom object with no COCO mapping - try the object name directly
        target_classes = [object_name]
    
    # Run YOLO inference
    results = yolo_model(color_bgr, verbose=False)
    
    best_detection = None
    best_conf = 0
    
    for result in results:
        if result.boxes is None:
            continue
            
        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            cls_name = yolo_model.names[cls_id]
            conf = float(box.conf[0])
            
            # Check if this class matches our target
            if cls_name.lower() in [t.lower() for t in target_classes]:
                if conf > best_conf and conf >= conf_threshold:
                    best_conf = conf
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    best_detection = (int(x1), int(y1), int(x2), int(y2), conf, cls_name)
    
    if best_detection is None:
        return None, None, None
    
    x1, y1, x2, y2, conf, cls_name = best_detection
    
    # Create mask from bounding box
    h, w = color_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    
    return (x1, y1, x2, y2), mask, conf


def draw_yolo_boxes(img, yolo_model, results, object_name, highlight_target=True):
    """
    Draw YOLO detection boxes on image.
    
    Args:
        img: Image to draw on (modified in place)
        yolo_model: YOLO model (for class names)
        results: YOLO results object
        object_name: Target object name to highlight
        highlight_target: Whether to highlight the target object differently
        
    Returns:
        img: Image with boxes drawn
    """
    target_classes = OBJECT_TO_YOLO_CLASS.get(object_name, [object_name])
    if target_classes is None:
        target_classes = [object_name]
    target_classes_lower = [t.lower() for t in target_classes]
    
    for result in results:
        if result.boxes is None:
            continue
            
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = yolo_model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            
            # Color: green for target, blue for others
            is_target = cls_name.lower() in target_classes_lower
            color = (0, 255, 0) if is_target and highlight_target else (255, 128, 0)
            thickness = 3 if is_target else 1
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            label = f"{cls_name} {conf:.2f}"
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, color, 2, cv2.LINE_AA)
    
    return img


# Global variable to store clicked point
clicked_point = None

def mouse_callback(event, x, y, flags, param):
    """Mouse callback for single-click point selection."""
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)
        logging.info(f"Point selected: ({x}, {y})")


def get_sam_mask(color_bgr, sam_predictor, window_name="SAM-init"):
    """
    SAM-powered one-click mask: click once on the object, SAM segments it automatically.
    
    Args:
        color_bgr: BGR image from camera
        sam_predictor: SAM predictor instance
        window_name: OpenCV window name
        
    Returns:
        np.ndarray: Binary mask (uint8, 0 or 1)
    """
    global clicked_point
    clicked_point = None
    
    # Convert to RGB for SAM
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    
    # Set image for SAM
    logging.info("Encoding image with SAM (this may take a moment)...")
    sam_predictor.set_image(color_rgb)
    
    # Create window and set mouse callback
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    # Display instructions
    display_img = color_bgr.copy()
    cv2.putText(
        display_img,
        "Click on the object to segment (ESC to cancel)",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.imshow(window_name, display_img)
    
    # Wait for click
    while clicked_point is None:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            cv2.destroyWindow(window_name)
            return np.zeros(color_bgr.shape[:2], dtype=np.uint8)
        cv2.imshow(window_name, display_img)
    
    # Run SAM prediction
    point_coords = np.array([[clicked_point[0], clicked_point[1]]])
    point_labels = np.array([1])  # 1 = foreground point
    
    logging.info("Running SAM segmentation...")
    masks, scores, logits = sam_predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True,
    )
    
    # Choose the best mask (highest score)
    best_mask_idx = np.argmax(scores)
    mask = masks[best_mask_idx].astype(np.uint8)
    
    # Visualize the mask
    vis = color_bgr.copy()
    mask_overlay = np.zeros_like(vis)
    mask_overlay[mask > 0] = [0, 255, 0]  # Green overlay
    vis = cv2.addWeighted(vis, 0.7, mask_overlay, 0.3, 0)
    cv2.circle(vis, clicked_point, 5, (0, 0, 255), -1)  # Red dot at click
    cv2.putText(
        vis,
        f"Mask score: {scores[best_mask_idx]:.2f} (Press any key to confirm)",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imshow(window_name, vis)
    cv2.waitKey(0)
    cv2.destroyWindow(window_name)
    
    logging.info(f"SAM mask created: {mask.sum()} pixels, score: {scores[best_mask_idx]:.2f}")
    return mask


def get_roi_mask(color_bgr, window_name="init-mask"):
    """
    Fallback: Simple bounding box ROI mask (used if SAM is unavailable).
    
    Args:
        color_bgr: BGR image from camera
        window_name: OpenCV window name
        
    Returns:
        np.ndarray: Binary mask (uint8, 0 or 1)
    """
    roi = cv2.selectROI(window_name, color_bgr, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(window_name)
    x, y, w, h = map(int, roi)
    mask = np.zeros(color_bgr.shape[:2], dtype=np.uint8)
    if w > 0 and h > 0:
        mask[y : y + h, x : x + w] = 1
    return mask


def intrinsics_to_K(intr):
    """Convert RealSense intrinsics to a 3x3 camera matrix."""
    # Explicitly cast all values to float to avoid float64 from pyrealsense
    K = np.array(
        [
            [float(intr.fx), 0.0, float(intr.ppx)],
            [0.0, float(intr.fy), float(intr.ppy)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return K


def build_estimator(mesh_path, debug_dir, est_refine_iter, track_refine_iter, debug):
    mesh = trimesh.load(mesh_path, force="mesh")
    
    # Convert mesh vertices/normals to float32 (trimesh uses float64 by default)
    mesh.vertices = mesh.vertices.astype(np.float32)
    mesh.vertex_normals = mesh.vertex_normals.astype(np.float32)
    
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3).astype(np.float32)

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=debug_dir,
        debug=debug,
        glctx=glctx,
    )

    est.est_refine_iter = est_refine_iter
    est.track_refine_iter = track_refine_iter
    return est, mesh, to_origin, bbox


def add_hud(img_bgr, fps, initialized, sam_enabled=False, continuous=False, recalibrate_hz=0):
    """Add heads-up display to the image."""
    text_color = (0, 255, 0) if initialized else (0, 0, 255)
    cv2.putText(
        img_bgr,
        f"FPS: {fps:4.1f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    
    if continuous:
        init_text = "r:reset  q:quit"
        mode_text = "Mode: CONTINUOUS (slow)"
        mode_color = (0, 165, 255)  # Orange
    elif recalibrate_hz > 0:
        init_text = "r:reset  q:quit"
        mode_text = f"Mode: SMART (verify @ {recalibrate_hz} Hz)"
        mode_color = (0, 255, 0)  # Green
    elif sam_enabled:
        init_text = "i:init(SAM)  r:reset  q:quit"
        mode_text = "Mode: SAM (manual)"
        mode_color = (0, 255, 255)
    else:
        init_text = "SPACE:init(YOLO) i:init(ROI)  r:reset  q:quit"
        mode_text = "Mode: YOLO+Track"
        mode_color = (0, 255, 255)
    
    cv2.putText(
        img_bgr,
        init_text,
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        text_color,
        2,
        cv2.LINE_AA,
    )
    
    cv2.putText(
        img_bgr,
        mode_text,
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        mode_color,
        1,
        cv2.LINE_AA,
    )
    
    return img_bgr


def main():
    parser = argparse.ArgumentParser(description="Live FoundationPose tracking with RealSense + YOLO")
    code_dir = os.path.dirname(os.path.realpath(__file__))
    
    parser.add_argument(
        "--object",
        type=str,
        default="can",
        help="Object folder name in object/ directory (e.g., can, cup, J, HEX, fg1)",
    )
    parser.add_argument("--width", type=int, default=640, help="Color/depth width")
    parser.add_argument("--height", type=int, default=480, help="Color/depth height")
    parser.add_argument("--fps", type=int, default=30, help="Sensor FPS (try 30)")
    parser.add_argument("--est_refine_iter", type=int, default=1, help="Init refinement iterations")
    parser.add_argument("--track_refine_iter", type=int, default=1, help="Tracking refinement iters")
    parser.add_argument("--debug_dir", type=str, default="debug/live_tracking", help="Debug output dir")
    parser.add_argument("--debug", type=int, default=1, help="0:off 1:basic 2:detailed")
    parser.add_argument("--axis_scale", type=float, default=0.1, help="Drawn axis length in meters")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview mode: show YOLO detections only, no FoundationPose tracking",
    )
    parser.add_argument(
        "--use-sam",
        action="store_true",
        help="Use SAM for manual initialization (press 'i') instead of YOLO auto-detect",
    )
    parser.add_argument(
        "--sam_checkpoint",
        type=str,
        default="checkpoints/sam_vit_h_4b8939.pth",
        help="Path to SAM checkpoint (vit_h model)",
    )
    parser.add_argument(
        "--yolo_model",
        type=str,
        default=None,
        help="YOLO model path (default: auto-detect trained model for object)",
    )
    parser.add_argument(
        "--yolo_conf",
        type=float,
        default=0.5,
        help="YOLO confidence threshold",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Continuous YOLO mode: re-register every frame (slow, ~2 FPS)",
    )
    parser.add_argument(
        "--verify_hz",
        type=float,
        default=2.0,
        help="YOLO verification frequency in Hz (default: 2 = check twice per second)",
    )
    parser.add_argument(
        "--lost_threshold",
        type=float,
        default=50.0,
        help="Distance threshold (pixels) between YOLO and tracked center to trigger re-register",
    )
    parser.add_argument(
        "--target_fps",
        type=float,
        default=30.0,
        help="Target tracking frequency in Hz (default: 30)",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record tracking data (video + poses) to debug directory",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable default image flip (if camera is NOT upside-down)",
    )
    args = parser.parse_args()

    set_logging_format()
    set_seed(0)
    
    # Preview mode: only show YOLO detections, no FoundationPose
    if args.preview:
        logging.info("PREVIEW MODE: Showing YOLO detections only")
        if not YOLO_AVAILABLE:
            logging.error("YOLO not available. Install: pip install ultralytics")
            sys.exit(1)
    
    # Find mesh file in object/ directory (same logic as FP.py)
    mesh_dir = Path(code_dir) / "object" / args.object
    if not mesh_dir.exists():
        logging.error(f"Object directory not found: {mesh_dir}")
        logging.info("Available objects:")
        obj_dir = Path(code_dir) / "object"
        if obj_dir.exists():
            for m in obj_dir.iterdir():
                if m.is_dir():
                    logging.info(f"  {m.name}")
        sys.exit(1)
    
    mesh_files = list(mesh_dir.glob("*.obj"))
    if len(mesh_files) == 0:
        logging.error(f"No .obj file found in {mesh_dir}")
        sys.exit(1)
    
    mesh_path = str(mesh_files[0])
    logging.info(f"Using mesh: {mesh_path}")

    os.makedirs(args.debug_dir, exist_ok=True)

    # Auto-detect YOLO model if not specified
    yolo_model_path = args.yolo_model
    if yolo_model_path is None:
        # Look for trained model: runs/detect/{object}_yolo/weights/best.pt
        trained_model = Path(code_dir) / "runs" / "detect" / f"{args.object}_yolo" / "weights" / "best.pt"
        if trained_model.exists():
            yolo_model_path = str(trained_model)
            logging.info(f"Auto-detected trained YOLO model: {yolo_model_path}")
        else:
            # Fall back to default YOLOv8n
            yolo_model_path = "yolov8n.pt"
            logging.info(f"No trained model found for '{args.object}', using default: {yolo_model_path}")
    
    # Initialize YOLO model
    yolo_model = None
    if YOLO_AVAILABLE:
        logging.info(f"Loading YOLO model: {yolo_model_path}")
        yolo_model = YOLO(yolo_model_path)
        logging.info("YOLO model loaded")
    else:
        logging.warning("YOLO not available. Using manual initialization only.")
    
    # Calculate verification interval from Hz
    verify_interval = 1.0 / args.verify_hz if args.verify_hz > 0 else 0
    logging.info(f"YOLO verification: {args.verify_hz} Hz (every {verify_interval:.2f}s)")
    logging.info(f"Lost threshold: {args.lost_threshold} pixels")
    
    # SAM config (disabled by default, use --use-sam to enable)
    sam_predictor = None
    sam_config = {
        "enabled": getattr(args, 'use_sam', False) and SAM_AVAILABLE,
        "checkpoint": args.sam_checkpoint,
        "loaded": False,
    }
    
    if sam_config["enabled"]:
        if not os.path.exists(args.sam_checkpoint):
            logging.warning(f"SAM checkpoint not found at {args.sam_checkpoint}")
            sam_config["enabled"] = False
        else:
            logging.info("SAM mode enabled (will load on first 'i' press)")
    
    # Skip FoundationPose in preview mode
    if args.preview:
        est, mesh, to_origin, bbox = None, None, None, None
        logging.info("Preview mode - FoundationPose not loaded")
    else:
        est, mesh, to_origin, bbox = build_estimator(
            mesh_path=mesh_path,
            debug_dir=args.debug_dir,
            est_refine_iter=args.est_refine_iter,
            track_refine_iter=args.track_refine_iter,
            debug=args.debug,
        )
        logging.info("Estimator ready")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    logging.info(f"Depth scale: {depth_scale}")

    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = intrinsics_to_K(intr)

    fps_hist = deque(maxlen=30)
    pose = None
    initialized = False
    
    # Frame rate control
    target_frame_time = 1.0 / args.target_fps
    last_process_time = 0
    
    # Verification timer
    last_verify_time = 0
    reregister_count = 0
    
    # Recording setup
    video_writer = None
    recorded_poses = []
    recording_start_time = None
    if args.record:
        logging.info(f"RECORDING ENABLED: Saving to {args.debug_dir}")
    
    # Mode logging
    if args.continuous:
        logging.info(f"CONTINUOUS MODE: Re-registering every frame (slow)")
    else:
        logging.info(f"SMART TRACKING: Fast track + YOLO verify @ {args.verify_hz} Hz (re-register if lost)")

    try:
        while True:
            # Frame rate limiting
            current_time = time.time()
            elapsed = current_time - last_process_time
            if elapsed < target_frame_time:
                # Skip frame to maintain target FPS
                time.sleep(max(0, target_frame_time - elapsed - 0.001))
            
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue
            
            last_process_time = time.time()

            color_bgr = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
            
            # Flip by default (camera is typically upside-down), use --no-flip to disable
            if not args.no_flip:
                color_bgr = cv2.flip(color_bgr, -1)  # -1 flips both horizontally and vertically
                depth = cv2.flip(depth, -1)
            
            color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

            t0 = time.time()
            
            # PREVIEW MODE: Just show YOLO detections
            if args.preview:
                vis_bgr = color_bgr.copy()
                if yolo_model is not None:
                    results = yolo_model(color_bgr, verbose=False)
                    vis_bgr = draw_yolo_boxes(vis_bgr, yolo_model, results, args.object)
                
                dt = time.time() - t0
                fps_hist.append(1.0 / dt if dt > 1e-4 else 0.0)
                fps_val = sum(fps_hist) / len(fps_hist) if fps_hist else 0.0
                
                # Add preview HUD
                cv2.putText(vis_bgr, f"FPS: {fps_val:4.1f}", (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis_bgr, f"PREVIEW MODE - Target: {args.object}", (10, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis_bgr, "Press q to quit", (10, 75),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                
                cv2.imshow("YOLO Preview", vis_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue
            
            # CONTINUOUS YOLO MODE: Re-register every frame
            if args.continuous and yolo_model is not None:
                bbox_det, mask, conf = get_yolo_detection(
                    yolo_model, color_bgr, args.object, args.yolo_conf
                )
                vis_rgb = color_rgb.copy()
                
                if bbox_det is not None and mask is not None and mask.sum() > 0:
                    # Draw YOLO detection box
                    x1, y1, x2, y2 = bbox_det
                    cv2.rectangle(vis_rgb, (x1, y1), (x2, y2), (255, 255, 0), 2)  # Yellow box
                    
                    # Register pose with YOLO mask
                    try:
                        pose = est.register(
                            K=K,
                            rgb=color_rgb,
                            depth=depth,
                            ob_mask=mask.astype(bool),
                            iteration=args.est_refine_iter,
                        )
                        initialized = True
                        
                        # Draw pose visualization
                        center_pose = pose @ np.linalg.inv(to_origin)
                        vis_rgb = draw_posed_3d_box(K, img=vis_rgb, ob_in_cam=center_pose, bbox=bbox)
                        vis_rgb = draw_xyz_axis(
                            vis_rgb,
                            ob_in_cam=center_pose,
                            scale=args.axis_scale,
                            K=K,
                            thickness=3,
                            transparency=0,
                            is_input_rgb=True,
                        )
                        cv2.putText(vis_rgb, f"YOLO conf={conf:.2f}", (x1, y1 - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    except Exception as e:
                        logging.warning(f"Registration failed: {e}")
                        cv2.putText(vis_rgb, "Registration failed", (10, 100),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                else:
                    # No detection
                    cv2.putText(vis_rgb, "Searching for object...", (10, 100),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                    initialized = False
            
            # SMART TRACKING MODE: Fast track + periodic YOLO verification
            elif initialized:
                current_time = time.time()
                
                # Regular fast tracking
                pose = est.track_one(
                    rgb=color_rgb,
                    depth=depth,
                    K=K,
                    iteration=est.track_refine_iter,
                )
                
                center_pose = pose @ np.linalg.inv(to_origin)
                
                # Project object center to image coordinates
                obj_center_3d = center_pose[:3, 3]  # Object center in camera frame
                obj_center_2d = K @ obj_center_3d
                tracked_center = (obj_center_2d[:2] / obj_center_2d[2]).astype(int)
                
                # Periodic YOLO verification to detect if tracking is lost
                do_verify = (
                    verify_interval > 0 and 
                    yolo_model is not None and 
                    (current_time - last_verify_time) >= verify_interval
                )
                
                is_lost = False
                yolo_center = None
                
                if do_verify:
                    last_verify_time = current_time
                    bbox_det, mask, conf = get_yolo_detection(
                        yolo_model, color_bgr, args.object, args.yolo_conf
                    )
                    
                    if bbox_det is not None:
                        x1, y1, x2, y2 = bbox_det
                        yolo_center = np.array([(x1 + x2) // 2, (y1 + y2) // 2])
                        
                        # Check distance between tracked center and YOLO center
                        distance = np.linalg.norm(tracked_center - yolo_center)
                        
                        if distance > args.lost_threshold:
                            logging.info(f"Tracking lost! Distance: {distance:.1f}px > {args.lost_threshold}px")
                            is_lost = True
                    else:
                        # YOLO can't see object but we think we're tracking - might be lost
                        # Check if tracked center is outside image bounds
                        h, w = color_rgb.shape[:2]
                        if (tracked_center[0] < 0 or tracked_center[0] >= w or
                            tracked_center[1] < 0 or tracked_center[1] >= h):
                            logging.info("Tracking lost! Object projected outside image")
                            is_lost = True
                
                # Re-register if lost
                if is_lost and yolo_model is not None:
                    bbox_det, mask, conf = get_yolo_detection(
                        yolo_model, color_bgr, args.object, args.yolo_conf
                    )
                    if mask is not None and mask.sum() > 0:
                        try:
                            pose = est.register(
                                K=K,
                                rgb=color_rgb,
                                depth=depth,
                                ob_mask=mask.astype(bool),
                                iteration=args.est_refine_iter,
                            )
                            center_pose = pose @ np.linalg.inv(to_origin)
                            reregister_count += 1
                            logging.info(f"Re-registered! Total re-registers: {reregister_count}")
                        except Exception as e:
                            logging.warning(f"Re-registration failed: {e}")
                
                # Draw clean visualization (for recording)
                vis_rgb = draw_posed_3d_box(K, img=color_rgb.copy(), ob_in_cam=center_pose, bbox=bbox)
                vis_rgb = draw_xyz_axis(
                    vis_rgb,
                    ob_in_cam=center_pose,
                    scale=args.axis_scale,
                    K=K,
                    thickness=3,
                    transparency=0,
                    is_input_rgb=True,
                )
                
                # Recording
                if args.record:
                    if recording_start_time is None:
                        recording_start_time = current_time
                    recorded_poses.append({
                        'time': current_time - recording_start_time,
                        'pose': pose.copy(),
                        'tracked_center': tracked_center.copy(),
                        'yolo_center': yolo_center.copy() if yolo_center is not None else None,
                        'is_lost': is_lost,
                    })
            else:
                vis_rgb = color_rgb.copy()
                
                # YOLO auto-detection (if not using SAM mode)
                if yolo_model is not None and not sam_config["enabled"]:
                    bbox_det, mask, conf = get_yolo_detection(
                        yolo_model, color_bgr, args.object, args.yolo_conf
                    )
                    if bbox_det is not None:
                        # Draw detection box
                        x1, y1, x2, y2 = bbox_det
                        cv2.rectangle(vis_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(vis_rgb, f"Detected! conf={conf:.2f}", (x1, y1 - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        cv2.putText(vis_rgb, "Press SPACE to initialize", (10, 100),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

            dt = time.time() - t0
            fps_hist.append(1.0 / dt if dt > 1e-4 else 0.0)
            fps_val = sum(fps_hist) / len(fps_hist) if fps_hist else 0.0

            vis_bgr = np.ascontiguousarray(vis_rgb[..., ::-1])
            
            # Video recording - clean version (just pose overlay on original image)
            if args.record and initialized:
                if video_writer is None:
                    h, w = vis_bgr.shape[:2]
                    video_path = os.path.join(args.debug_dir, "tracking_record.mp4")
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (w, h))
                    logging.info(f"Recording video to {video_path}")
                video_writer.write(vis_bgr)
            
            # Add debug visuals for display only (not recorded)
            display_bgr = vis_bgr.copy()
            if initialized:
                # Draw tracked center (green)
                cv2.circle(display_bgr, tuple(tracked_center), 5, (0, 255, 0), -1)
                # Draw YOLO center if available (blue) with line
                if yolo_center is not None:
                    cv2.circle(display_bgr, tuple(yolo_center), 5, (255, 0, 0), -1)
                    cv2.line(display_bgr, tuple(tracked_center), tuple(yolo_center), (0, 255, 255), 2)
                # Show re-register count
                cv2.putText(display_bgr, f"Re-registers: {reregister_count}", 
                           (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Add HUD for display only
            display_bgr = add_hud(display_bgr, fps=fps_val, initialized=initialized, sam_enabled=sam_config["enabled"], continuous=args.continuous, recalibrate_hz=args.verify_hz)
            cv2.imshow("FoundationPose Live", display_bgr)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                initialized = False
                pose = None
                logging.info("Tracking reset")
            
            # SPACE key: Auto-initialize with YOLO detection
            if key == ord(" ") and not initialized and yolo_model is not None:
                bbox_det, mask, conf = get_yolo_detection(
                    yolo_model, color_bgr, args.object, args.yolo_conf
                )
                if mask is not None and mask.sum() > 0:
                    logging.info(f"YOLO detection: initializing with {mask.sum()} pixels (conf={conf:.2f})")
                    pose = est.register(
                        K=K,
                        rgb=color_rgb,
                        depth=depth,
                        ob_mask=mask.astype(bool),
                        iteration=est.est_refine_iter,
                    )
                    initialized = True
                    logging.info("Initialization complete")
                else:
                    logging.info("No detection found. Move object into view.")
            
            # 'i' key: Manual init with SAM or ROI
            if key == ord("i"):
                # Lazy load SAM on first init (saves GPU memory until needed)
                if sam_config["enabled"] and not sam_config["loaded"]:
                    try:
                        logging.info(f"Loading SAM model from {sam_config['checkpoint']}...")
                        sam = sam_model_registry["vit_h"](checkpoint=sam_config["checkpoint"])
                        sam.to(device="cuda")
                        sam_predictor = SamPredictor(sam)
                        sam_config["loaded"] = True
                        logging.info("SAM loaded! Click on object to segment.")
                    except Exception as e:
                        logging.warning(f"Failed to load SAM: {e}. Using simple ROI.")
                        sam_config["enabled"] = False
                
                if sam_predictor is not None:
                    logging.info("Click on object for SAM segmentation")
                    mask = get_sam_mask(color_bgr, sam_predictor)
                else:
                    logging.info("Draw ROI for initialization")
                    mask = get_roi_mask(color_bgr)
                
                if mask.sum() == 0:
                    logging.info("Empty mask, skipping init")
                    continue
                
                logging.info(f"Mask created with {mask.sum()} pixels")
                pose = est.register(
                    K=K,
                    rgb=color_rgb,
                    depth=depth,
                    ob_mask=mask.astype(bool),
                    iteration=est.est_refine_iter,
                )
                initialized = True
                logging.info("Initialization complete")
    finally:
        # Save recording data
        if args.record:
            if video_writer is not None:
                video_writer.release()
                logging.info(f"Video saved to {os.path.join(args.debug_dir, 'tracking_record.mp4')}")
            
            if recorded_poses:
                # Save poses as numpy
                poses_path = os.path.join(args.debug_dir, "recorded_poses.npz")
                np.savez(
                    poses_path,
                    times=np.array([p['time'] for p in recorded_poses]),
                    poses=np.array([p['pose'] for p in recorded_poses]),
                    tracked_centers=np.array([p['tracked_center'] for p in recorded_poses]),
                    is_lost=np.array([p['is_lost'] for p in recorded_poses]),
                )
                logging.info(f"Poses saved to {poses_path}")
                logging.info(f"Total frames: {len(recorded_poses)}, Re-registers: {reregister_count}")
        
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
