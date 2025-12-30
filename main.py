# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


from estimater import *
from datareader import *
import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import glob
import sys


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


def plot_trajectory(debug_dir, output_path=None):
    """
    Plot the 3D trajectory of the object in camera frame.

    Args:
        debug_dir (str): Directory containing the ob_in_cam pose files.
        output_path (str, optional): Path to save the plot. If None, displays interactively.
    """
    pose_dir = os.path.join(debug_dir, 'ob_in_cam')
    if not os.path.exists(pose_dir):
        logging.error(f"Pose directory not found: {pose_dir}")
        return

    # Load all pose files
    pose_files = sorted(glob.glob(os.path.join(pose_dir, '*.txt')))
    if len(pose_files) == 0:
        logging.error(f"No pose files found in {pose_dir}")
        return

    # Extract 3D positions from poses
    positions = []
    for pose_file in pose_files:
        pose = np.loadtxt(pose_file).reshape(4, 4)
        # Extract translation (3D position in camera frame)
        position = pose[:3, 3]
        positions.append(position)

    positions = np.array(positions)
    logging.info(f"Loaded {len(positions)} poses")

    # Create 3D plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot trajectory
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
            'b-', linewidth=2, label='Trajectory', alpha=0.7)
    ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2], 
              c=range(len(positions)), cmap='viridis', s=50, 
              label='Poses', alpha=0.8)

    # Mark start and end points
    ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2], 
              c='green', s=200, marker='o', label='Start', edgecolors='black', linewidths=2)
    ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], 
              c='red', s=200, marker='s', label='End', edgecolors='black', linewidths=2)

    # Set labels and title
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_zlabel('Z (m)', fontsize=12)
    ax.set_title('Object Trajectory in Camera Frame', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Set equal aspect ratio for better visualization
    max_range = np.array([positions[:, 0].max() - positions[:, 0].min(),
                         positions[:, 1].max() - positions[:, 1].min(),
                         positions[:, 2].max() - positions[:, 2].min()]).max() / 2.0
    mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    # Save or show
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logging.info(f"Trajectory plot saved to {output_path}")
    else:
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run FoundationPose on custom data')
    code_dir = os.path.dirname(os.path.realpath(__file__))
    
    parser.add_argument('--data_folder', type=str, required=True,
                       help='Name of the folder in data/ directory (e.g., testrun_real, testrun_zed)')
    parser.add_argument('--est_refine_iter', type=int, default=2,
                       help='Number of refinement iterations for initial registration')
    parser.add_argument('--track_refine_iter', type=int, default=15,
                       help='Number of refinement iterations for tracking (higher = more stable but slower)')
    parser.add_argument('--pose_smoothing', type=float, default=0.2,
                       help='Pose smoothing factor (0-1, higher = more smoothing, 0 = no smoothing)')
    parser.add_argument('--save_video', action='store_true', default=True,
                       help='Save tracking video (default: True)')
    parser.add_argument('--fps', type=float, default=30.0,
                       help='FPS for output video')
    parser.add_argument('--debug', type=int, default=1,
                       help='Debug level (0=off, 1=basic, 2=detailed, 3=verbose)')
    parser.add_argument('--debug_dir', type=str, default=None,
                       help='Debug output directory (default: code_dir/debug)')
    parser.add_argument('--plot_only', action='store_true',
                       help='Only plot trajectory from existing results, skip pose estimation')
    
    args = parser.parse_args()

    set_logging_format()
    set_seed(0)

    # Construct paths
    data_dir = os.path.join(code_dir, 'data', args.data_folder)
    if not os.path.exists(data_dir):
        logging.error(f"Data directory not found: {data_dir}")
        sys.exit(1)

    # Find mesh file
    mesh_dir = os.path.join(data_dir, 'mesh')
    if not os.path.exists(mesh_dir):
        logging.error(f"Mesh directory not found: {mesh_dir}")
        sys.exit(1)
    
    mesh_files = glob.glob(os.path.join(mesh_dir, '*.obj'))
    if len(mesh_files) == 0:
        logging.error(f"No .obj mesh file found in {mesh_dir}")
        sys.exit(1)
    
    mesh_file = mesh_files[0]  # Use first .obj file found
    logging.info(f"Using mesh file: {mesh_file}")

    # Set debug directory
    if args.debug_dir is None:
        debug_dir = os.path.join(code_dir, 'debug', args.data_folder)
    else:
        debug_dir = args.debug_dir

    if not args.plot_only:
        # Run pose estimation
        mesh = trimesh.load(mesh_file)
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
                            debug_dir=debug_dir, debug=debug, glctx=glctx)
        logging.info("Estimator initialization done")

        reader = CustomYcbineoatReader(video_dir=data_dir, shorter_side=None, zfar=np.inf)
        logging.info(f"Found {len(reader.color_files)} frames")

        # Initialize pose smoothing
        smoothed_pose = None
        video_frames = []  # Store frames for video

        for i in range(len(reader.color_files)):
            logging.info(f'Processing frame {i+1}/{len(reader.color_files)}')
            color = reader.get_color(i)
            depth = reader.get_depth(i)
            
            if i == 0:
                mask = reader.get_mask(0)
                if mask.sum() == 0:
                    logging.error("First frame mask is empty! Cannot register. Please ensure mask file exists.")
                    sys.exit(1)
                mask = mask.astype(bool)
                pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=mask, 
                                  iteration=args.est_refine_iter)
                smoothed_pose = pose.copy()

                if debug >= 3:
                    m = mesh.copy()
                    m.apply_transform(pose)
                    m.export(f'{debug_dir}/model_tf.obj')
                    xyz_map = depth2xyzmap(depth, reader.K)
                    valid = depth >= 0.001
                    pcd = toOpen3dCloud(xyz_map[valid], color[valid])
                    o3d.io.write_point_cloud(f'{debug_dir}/scene_complete.ply', pcd)
            else:
                pose = est.track_one(rgb=color, depth=depth, K=reader.K, 
                                   iteration=args.track_refine_iter)
                
                # Apply exponential smoothing to reduce jitter
                if args.pose_smoothing > 0:
                    alpha = args.pose_smoothing
                    
                    # Smooth translation
                    trans_smooth = smoothed_pose[:3, 3]
                    trans_new = pose[:3, 3]
                    trans_diff = np.linalg.norm(trans_new - trans_smooth)
                    
                    # Only smooth if translation change is reasonable (less than 10cm)
                    if trans_diff < 0.1:  # 10cm threshold
                        smoothed_pose[:3, 3] = alpha * trans_smooth + (1 - alpha) * trans_new
                    else:
                        # Large jump - might be tracking failure, use new pose but with some smoothing
                        smoothed_pose[:3, 3] = 0.9 * trans_smooth + 0.1 * trans_new
                        logging.warning(f"Large translation jump detected at frame {i}: {trans_diff:.4f}m")
                    
                    # Smooth rotation using quaternion interpolation
                    try:
                        from scipy.spatial.transform import Rotation as R
                        R_smooth = R.from_matrix(smoothed_pose[:3, :3])
                        R_new = R.from_matrix(pose[:3, :3])
                        
                        # Convert to quaternions and interpolate
                        q_smooth = R_smooth.as_quat()
                        q_new = R_new.as_quat()
                        
                        # Check if we need to flip quaternion (q and -q represent same rotation)
                        if np.dot(q_smooth, q_new) < 0:
                            q_new = -q_new
                        
                        # Spherical linear interpolation
                        dot = np.clip(np.dot(q_smooth, q_new), -1.0, 1.0)
                        theta = np.arccos(abs(dot))
                        
                        if theta > 0.1:  # Large rotation change - might be tracking failure
                            # Use less smoothing for large changes
                            interp_alpha = 0.9
                            logging.warning(f"Large rotation change detected at frame {i}: {np.degrees(theta):.2f}°")
                        else:
                            interp_alpha = alpha
                        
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
                        # Fallback: simple matrix interpolation with re-orthonormalization
                        R_smooth = smoothed_pose[:3, :3]
                        R_new = pose[:3, :3]
                        R_blended = alpha * R_smooth + (1 - alpha) * R_new
                        U, _, Vt = np.linalg.svd(R_blended)
                        smoothed_pose[:3, :3] = U @ Vt
                    
                    pose = smoothed_pose.copy()
                else:
                    smoothed_pose = pose.copy()

            os.makedirs(f'{debug_dir}/ob_in_cam', exist_ok=True)
            np.savetxt(f'{debug_dir}/ob_in_cam/{reader.id_strs[i]}.txt', pose.reshape(4,4))

            if debug >= 1:
                center_pose = pose @ np.linalg.inv(to_origin)
                vis = draw_posed_3d_box(reader.K, img=color, ob_in_cam=center_pose, bbox=bbox)
                vis = draw_xyz_axis(color, ob_in_cam=center_pose, scale=0.1, K=reader.K, 
                                  thickness=3, transparency=0, is_input_rgb=True)
                
                # Add frame number text
                cv2.putText(vis, f'Frame {i+1}/{len(reader.color_files)}', (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                
                cv2.imshow('1', vis[...,::-1])
                cv2.waitKey(1)
                
                # Store frame for video (convert BGR to RGB for imageio)
                if args.save_video:
                    video_frames.append(vis)

            if debug >= 2:
                os.makedirs(f'{debug_dir}/track_vis', exist_ok=True)
                imageio.imwrite(f'{debug_dir}/track_vis/{reader.id_strs[i]}.png', vis)

        logging.info("Pose estimation completed")
        
        # Save video
        if args.save_video and len(video_frames) > 0:
            video_path = os.path.join(debug_dir, 'tracking_video.mp4')
            logging.info(f"Saving video with {len(video_frames)} frames to {video_path}")
            try:
                imageio.mimsave(video_path, video_frames, fps=args.fps, codec='libx264', quality=8)
                logging.info(f"Video saved successfully to {video_path}")
            except Exception as e:
                logging.warning(f"Failed to save video with imageio: {e}")
                logging.info("Trying alternative method with cv2.VideoWriter...")
                # Fallback to cv2.VideoWriter
                try:
                    h, w = video_frames[0].shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter(video_path, fourcc, args.fps, (w, h))
                    for frame in video_frames:
                        # Convert RGB to BGR for cv2
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        out.write(frame_bgr)
                    out.release()
                    logging.info(f"Video saved successfully to {video_path}")
                except Exception as e2:
                    logging.error(f"Failed to save video with cv2: {e2}")

    # Plot trajectory
    plot_output_path = os.path.join(debug_dir, 'trajectory_plot.png')
    plot_trajectory(debug_dir, output_path=plot_output_path)
    logging.info("Done!")

