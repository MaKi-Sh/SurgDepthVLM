import open3d as o3d
import numpy as np
import argparse
import cv2
from pathlib import Path

# Stereo/Tests, resolved from this file so the script runs from any directory
TESTS = Path(__file__).resolve().parent.parent / "Tests"
def sBGM(K, rectified_left, rectified_right, gray_left, gray_right): 
    min_disp = 224
    num_disp = 16 * 15  # 240 -> searches 224..463

    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=window_size,
        P1=8 * 1 * window_size**2,   # Smoothness penalty for small disparity changes (1 channel)
        P2=32 * 1 * window_size**2,  # Smoothness penalty for larger disparity changes (P2 > P1)
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,  # Fast 3-way pass; use MODE_HH for full 8-direction SGM
    )
    disparity_fixed = stereo.compute(gray_left, gray_right)
    disparity = disparity_fixed.astype(np.float32) / 16.0

# convert into point cloud
    point_cloud = cv2.reprojectImageTo3D(disparity, Q_loaded)
    h, w = point_cloud.shape[:2]
    colors = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2RGB)
# SGBM marks unmatched pixels with min_disp - 1; drop them
    mask = (disparity > min_disp) & np.isfinite(point_cloud).all(axis=2)
    valid_points = point_cloud[mask]
    valid_colors = colors[mask] / 255.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(valid_points)
    pcd.colors = o3d.utility.Vector3dVector(valid_colors)
    pcd.transform([[1, 0, 0, 0],
                [0, -1, 0, 0],
                [0, 0, -1, 0],
                [0, 0, 0, 1]])
    return [pcd]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gray_left", type=str, nargs="?", default=str(TESTS / "grayleft.png"))
    parser.add_argument("--gray_right", type=str, nargs="?", default=str(TESTS / "grayright.png"))
    parser.add_argument("--recleft", type=str, nargs="?", default=str(TESTS / "recleft.png"))
    parser.add_argument("--Q", type=str, nargs="?", default=str(TESTS / "disparity_to_depth_calib.yml"))
    args = parser.parse_args()
    fs_read = cv2.FileStorage(args.Q, cv2.FILE_STORAGE_READ)
    Q_loaded = fs_read.getNode("Q").mat()
    fs_read.release()
    if Q_loaded is None:
        raise FileNotFoundError(f"Could not read Q matrix from {args.Q}")

# find pixel disparity
# SGM is traditional approach
    gray_left = cv2.imread(args.gray_left, cv2.IMREAD_GRAYSCALE)
    gray_right = cv2.imread(args.gray_right, cv2.IMREAD_GRAYSCALE)
    rectified_left = cv2.imread(args.recleft)
    for name, img in [("gray_left", gray_left), ("gray_right", gray_right), ("recleft", rectified_left)]:
        if img is None:
            raise FileNotFoundError(f"Could not read --{name} image: {getattr(args, name)}")
    window_size = 5
# CALIB_ZERO_DISPARITY gives both rectified cameras the same cx, so the
# cx offset (doffs = cx1 - cx0, ~209 px here) is added to every disparity.
# Search range must cover true disparity + doffs (~239..452 px for Adirondack).
    min_disp = 224
    num_disp = 16 * 15  # 240 -> searches 224..463

    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=window_size,
        P1=8 * 1 * window_size**2,   # Smoothness penalty for small disparity changes (1 channel)
        P2=32 * 1 * window_size**2,  # Smoothness penalty for larger disparity changes (P2 > P1)
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,  # Fast 3-way pass; use MODE_HH for full 8-direction SGM
    )
    disparity_fixed = stereo.compute(gray_left, gray_right)
    disparity = disparity_fixed.astype(np.float32) / 16.0

# convert into point cloud
    point_cloud = cv2.reprojectImageTo3D(disparity, Q_loaded)
    h, w = point_cloud.shape[:2]
    colors = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2RGB)
# SGBM marks unmatched pixels with min_disp - 1; drop them
    mask = (disparity > min_disp) & np.isfinite(point_cloud).all(axis=2)
    valid_points = point_cloud[mask]
    valid_colors = colors[mask] / 255.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(valid_points)
    pcd.colors = o3d.utility.Vector3dVector(valid_colors)
    pcd.transform([[1, 0, 0, 0],
                [0, -1, 0, 0],
                [0, 0, -1, 0],
                [0, 0, 0, 1]])
    o3d.visualization.draw_geometries([pcd])
