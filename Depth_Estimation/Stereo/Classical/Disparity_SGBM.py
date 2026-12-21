import open3d as o3d
import numpy as np
import cv2
from pathlib import Path

# Stereo/Tests, resolved from this file so the script runs from any directory
TESTS = Path(__file__).resolve().parent.parent / "Tests"


def sGBM(K, Q, rectified_left, rectified_right, gray_left, gray_right, args):
    window_size = 5
    min_disp = 16
    num_disp = 16 * 18  # 288 -> searches 16..303 (covers 99.5% of SCARED ground-truth disparities)

    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=window_size,
        P1=8
        * 1
        * window_size**2,  # Smoothness penalty for small disparity changes (1 channel)
        P2=32
        * 1
        * window_size**2,  # Smoothness penalty for larger disparity changes (P2 > P1)
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,  # Fast 3-way pass; use MODE_HH for full 8-direction SGM
    )
    disparity_fixed = stereo.compute(gray_left, gray_right)
    disparity = disparity_fixed.astype(np.float32) / 16.0
    valid = disparity > min_disp
    disp_norm = np.zeros(disparity.shape, np.uint8)
    if valid.any():
        lo, hi = disparity[valid].min(), disparity[valid].max()
        disp_norm[valid] = ((disparity[valid] - lo) / max(hi - lo, 1e-6) * 255).astype(
            np.uint8
        )
    disp_color = cv2.applyColorMap(disp_norm, cv2.COLORMAP_TURBO)  # (H, W, 3) BGR
    disp_color[~valid] = 0  # invalid pixels -> black
    vis = np.concatenate(
        [
            cv2.cvtColor(rectified_left, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(disp_color, cv2.COLOR_BGR2RGB),
        ],
        axis=1,
    )
    # convert into point cloud
    point_cloud = cv2.reprojectImageTo3D(disparity, Q)
    h, w = point_cloud.shape[:2]
    colors = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2RGB)
    # SGBM marks unmatched pixels with min_disp - 1; drop them
    mask = (disparity > min_disp) & np.isfinite(point_cloud).all(axis=2)
    valid_points = point_cloud[mask]
    valid_colors = colors[mask] / 255.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(valid_points)
    pcd.colors = o3d.utility.Vector3dVector(valid_colors)
    keep_mask = (np.asarray(pcd.points)[:, 2] > 0) & (
        np.asarray(pcd.points)[:, 2] <= args.z_far
    )
    keep_ids = np.arange(len(np.asarray(pcd.points)))[keep_mask]
    pcd = pcd.select_by_index(keep_ids)

    if args.denoise_cloud:
        cl, ind = pcd.remove_radius_outlier(
            nb_points=args.denoise_nb_points, radius=args.denoise_radius
        )
        pcd = pcd.select_by_index(ind)
    pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    # raw disparity in px, 0 = invalid
    disparity_out = np.where(valid, disparity, 0).astype(np.float32)
    return pcd, disparity_out
