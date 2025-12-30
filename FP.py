# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
FoundationPose wrapper for FPdata recordings.

Usage:
    cd ~/Desktop/FoundationPose
    conda activate foundationpose
    python FP.py --name Jmanip1 --camera zed --mesh J
    python FP.py --name Jmanip1 --camera realsense --mesh J
"""

from estimater import *
from datareader import *
import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import glob
import sys
from pathlib import Path


# Path to FPdata folder (cross-folder reference)
FPDATA_ROOT = Path("/home/jeff/Desktop/FPdata")


class CustomYcbineoatReader(YcbineoatReader):
    """
    Custom reader that handles mask files with '_mask' suffix (from SAM2D).
    """
    def get_mask(self, i):
        """
        Override to handle both '000000.png' and '000000_mask.png' naming conventions.
        
        Args:
            i (int): Frame index.
            
        Returns:
            np.ndarray: Mask as uint8 array.
        """
        color_file = self.color_files[i]
        base_name = os.path.basename(color_file)
        name_no_ext = os.path.splitext(base_name)[0]
        masks_dir = os.path.join(os.path.dirname(color_file).replace('rgb', 'masks'))
        
        # Try both naming conventions
        mask_paths = [
            os.path.join(masks_dir, f"{name_no_ext}_mask.png"),  # SAM2D format
            os.path.join(masks_dir, f"{name_no_ext}.png"),       # Standard format
        ]
        
        mask = None
        for mask_path in mask_paths:
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, -1)
                if mask is not None:
                    break
        
        if mask is None:
            logging.warning(f"No mask found for frame {i} (tried: {mask_paths})")
            # Return empty mask
            mask = np.zeros((self.H, self.W), dtype=np.uint8)
        else:
            # Handle multi-channel masks
            if len(mask.shape) == 3:
                for c in range(3):
                    if mask[..., c].sum() > 0:
                        mask = mask[..., c]
                        break
            mask = cv2.resize(mask, (self.W, self.H), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 0).astype(np.uint8)
        
        return mask


def save_trajectory_npy(poses: list, output_path: Path):
    """
    Save trajectory as numpy array.
    
    Args:
        poses: List of 4x4 pose matrices
        output_path: Path to save .npy file
    """
    poses_array = np.array(poses)  # (N, 4, 4)
    
    # Also extract just positions for easier plotting
    positions = poses_array[:, :3, 3]  # (N, 3)
    
    np.save(output_path / "object_poses.npy", poses_array)
    np.save(output_path / "object_trajectory.npy", positions)
    
    logging.info(f"[SAVED] Object poses -> {output_path / 'object_poses.npy'}")
    logging.info(f"[SAVED] Object trajectory -> {output_path / 'object_trajectory.npy'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run FoundationPose on FPdata recordings')
    code_dir = os.path.dirname(os.path.realpath(__file__))
    
    parser.add_argument('--name', type=str, required=True,
                       help='Recording name in FPdata/data/ (e.g., Jmanip1)')
    parser.add_argument('--camera', type=str, default='zed', choices=['zed', 'realsense'],
                       help='Camera to use (zed or realsense)')
    parser.add_argument('--mesh', type=str, required=True,
                       help='Mesh folder name in FoundationPose/object/ (e.g., J, HEX, fg1)')
    parser.add_argument('--est_refine_iter', type=int, default=2,
                       help='Number of refinement iterations for initial registration')
    parser.add_argument('--track_refine_iter', type=int, default=15,
                       help='Number of refinement iterations for tracking')
    parser.add_argument('--pose_smoothing', type=float, default=0.2,
                       help='Pose smoothing factor (0-1, higher = more smoothing)')
    parser.add_argument('--save_video', action='store_true', default=True,
                       help='Save tracking video')
    parser.add_argument('--fps', type=float, default=15.0,
                       help='FPS for output video')
    parser.add_argument('--debug', type=int, default=1,
                       help='Debug level (0=off, 1=basic, 2=detailed)')
    parser.add_argument('--plot_only', action='store_true',
                       help='Only plot trajectory from existing results')
    
    args = parser.parse_args()

    set_logging_format()
    set_seed(0)

    # Construct data path in FPdata
    data_dir = FPDATA_ROOT / "data" / args.name / args.camera
    if not data_dir.exists():
        logging.error(f"Data directory not found: {data_dir}")
        logging.info(f"Available recordings:")
        data_root = FPDATA_ROOT / "data"
        if data_root.exists():
            for d in data_root.iterdir():
                if d.is_dir():
                    cams = [c.name for c in d.iterdir() if c.is_dir() and c.name in ['zed', 'realsense']]
                    logging.info(f"  {d.name}: {cams}")
        sys.exit(1)

    # Find mesh file in FoundationPose/object/
    mesh_dir = Path(code_dir) / "object" / args.mesh
    if not mesh_dir.exists():
        logging.error(f"Mesh directory not found: {mesh_dir}")
        logging.info(f"Available meshes:")
        obj_dir = Path(code_dir) / "object"
        if obj_dir.exists():
            for m in obj_dir.iterdir():
                if m.is_dir():
                    logging.info(f"  {m.name}")
        sys.exit(1)
    
    mesh_files = list(mesh_dir.glob("*.obj"))
    if len(mesh_files) == 0:
        logging.error(f"No .obj mesh file found in {mesh_dir}")
        sys.exit(1)
    
    mesh_file = mesh_files[0]
    logging.info(f"Using mesh file: {mesh_file}")

    # Output directory in FPdata/data/{name}/traj/FP/{camera}/
    output_dir = FPDATA_ROOT / "data" / args.name / "traj" / "FP" / args.camera
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Debug directory (for visualization frames)
    debug_dir = output_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        # Run pose estimation
        mesh = trimesh.load(str(mesh_file))
        logging.info("Mesh loaded")

        debug = args.debug
        os.system(f'rm -rf {debug_dir}/* && mkdir -p {debug_dir}/track_vis {debug_dir}/ob_in_cam')

        to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)

        scorer = ScorePredictor()
        refiner = PoseRefinePredictor()
        glctx = dr.RasterizeCudaContext()
        est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, 
                            mesh=mesh, scorer=scorer, refiner=refiner, 
                            debug_dir=str(debug_dir), debug=debug, glctx=glctx)
        logging.info("Estimator initialization done")

        reader = CustomYcbineoatReader(video_dir=str(data_dir), shorter_side=None, zfar=np.inf)
        logging.info(f"Found {len(reader.color_files)} frames")

        # Initialize pose smoothing
        smoothed_pose = None
        video_frames = []
        all_poses = []  # Store all poses for trajectory

        for i in range(len(reader.color_files)):
            logging.info(f'Processing frame {i+1}/{len(reader.color_files)}')
            color = reader.get_color(i)
            depth = reader.get_depth(i)
            
            if i == 0:
                mask = reader.get_mask(0)
                if mask.sum() == 0:
                    logging.error("First frame mask is empty! Cannot register.")
                    sys.exit(1)
                mask = mask.astype(bool)
                pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=mask, 
                                  iteration=args.est_refine_iter)
                smoothed_pose = pose.copy()
            else:
                pose = est.track_one(rgb=color, depth=depth, K=reader.K, 
                                   iteration=args.track_refine_iter)
                
                # Apply exponential smoothing
                if args.pose_smoothing > 0:
                    alpha = args.pose_smoothing
                    
                    # Smooth translation
                    trans_smooth = smoothed_pose[:3, 3]
                    trans_new = pose[:3, 3]
                    trans_diff = np.linalg.norm(trans_new - trans_smooth)
                    
                    if trans_diff < 0.1:
                        smoothed_pose[:3, 3] = alpha * trans_smooth + (1 - alpha) * trans_new
                    else:
                        smoothed_pose[:3, 3] = 0.9 * trans_smooth + 0.1 * trans_new
                        logging.warning(f"Large translation jump at frame {i}: {trans_diff:.4f}m")
                    
                    # Smooth rotation
                    try:
                        from scipy.spatial.transform import Rotation as R
                        R_smooth = R.from_matrix(smoothed_pose[:3, :3])
                        R_new = R.from_matrix(pose[:3, :3])
                        
                        q_smooth = R_smooth.as_quat()
                        q_new = R_new.as_quat()
                        
                        if np.dot(q_smooth, q_new) < 0:
                            q_new = -q_new
                        
                        dot = np.clip(np.dot(q_smooth, q_new), -1.0, 1.0)
                        theta = np.arccos(abs(dot))
                        
                        interp_alpha = 0.9 if theta > 0.1 else alpha
                        
                        if abs(theta) < 1e-6:
                            q_interp = q_smooth
                        else:
                            sin_theta = np.sin(theta)
                            w1 = np.sin((1 - interp_alpha) * theta) / sin_theta
                            w2 = np.sin(interp_alpha * theta) / sin_theta
                            q_interp = w1 * q_smooth + w2 * q_new
                            q_interp = q_interp / np.linalg.norm(q_interp)
                        
                        R_interp = R.from_quat(q_interp)
                        smoothed_pose[:3, :3] = R_interp.as_matrix()
                    except ImportError:
                        R_smooth = smoothed_pose[:3, :3]
                        R_new = pose[:3, :3]
                        R_blended = alpha * R_smooth + (1 - alpha) * R_new
                        U, _, Vt = np.linalg.svd(R_blended)
                        smoothed_pose[:3, :3] = U @ Vt
                    
                    pose = smoothed_pose.copy()
                else:
                    smoothed_pose = pose.copy()

            # Save pose
            all_poses.append(pose.copy())
            os.makedirs(f'{debug_dir}/ob_in_cam', exist_ok=True)
            np.savetxt(f'{debug_dir}/ob_in_cam/{reader.id_strs[i]}.txt', pose.reshape(4,4))

            if debug >= 1:
                center_pose = pose @ np.linalg.inv(to_origin)
                vis = draw_posed_3d_box(reader.K, img=color, ob_in_cam=center_pose, bbox=bbox)
                vis = draw_xyz_axis(color, ob_in_cam=center_pose, scale=0.1, K=reader.K, 
                                  thickness=3, transparency=0, is_input_rgb=True)
                
                cv2.putText(vis, f'Frame {i+1}/{len(reader.color_files)}', (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                
                cv2.imshow('FoundationPose', vis[...,::-1])
                cv2.waitKey(1)
                
                if args.save_video:
                    video_frames.append(vis)

            if debug >= 2:
                os.makedirs(f'{debug_dir}/track_vis', exist_ok=True)
                imageio.imwrite(f'{debug_dir}/track_vis/{reader.id_strs[i]}.png', vis)

        logging.info("Pose estimation completed")
        
        # Save trajectory to FPdata
        save_trajectory_npy(all_poses, output_dir)
        
        # Save video
        if args.save_video and len(video_frames) > 0:
            video_path = output_dir / 'tracking_video.mp4'
            logging.info(f"Saving video with {len(video_frames)} frames")
            try:
                h, w = video_frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(str(video_path), fourcc, args.fps, (w, h))
                for frame in video_frames:
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    out.write(frame_bgr)
                out.release()
                logging.info(f"Video saved -> {video_path}")
            except Exception as e:
                logging.error(f"Failed to save video: {e}")

    cv2.destroyAllWindows()
    logging.info("Done!")
    logging.info(f"Output saved to: {output_dir}")

