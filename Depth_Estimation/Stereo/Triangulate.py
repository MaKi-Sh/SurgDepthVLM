from pathlib import Path 
import open3d as o3d
import numpy as np
import cv2
calibration_file = Path("/home/MakiSh/Downloads/Adirondack-perfect/calib.txt")
image_file_left = Path("/home/MakiSh/Downloads/Adirondack-perfect/im0.png")
image_file_right = Path("/home/MakiSh/Downloads/Adirondack-perfect/im1.png")
data = {}
for line in calibration_file.read_text(encoding="utf-8").splitlines():
    if ":" in line: 
        name, raw_vals = line.split(":", 1)
        data[name.strip()] = raw_vals.split()
l_c = data["Camera-0-C"]
r_c = data["Camera-1-C"]
l_k = data["Camera-0-K"]
r_k = data["Camera-1-K"]
l_f = data["Camera-0-F"]
r_f = data["Camera-1-F"]
rot = data["Extrinsic-Omega"]
trans = data["Extrinsic-T"]
print(l_c)
print(r_c)
print(l_k)
print(r_k)
print(l_f)
print(r_f)
print(rot)
print(trans)
# Rectify images 
cameraMatrix1 = [[l_f[0], 0, l_c[0]], [0, l_f[1], l_c[1]], [0, 0, 1]]
distCoeffs1 = l_k
cameraMatrix2 = [[r_f[0], 0, r_c[0]], [0, r_f[1], r_c[1]], [0, 0, 1]]
distCoeffs2 = r_k
rot = np.array(rot, dtype=np.float64)
cameraMatrix1 = np.array(cameraMatrix1, dtype=np.float64)
distCoeffs1 = np.array(distCoeffs1, dtype=np.float64)
cameraMatrix2 = np.array(cameraMatrix2, dtype=np.float64)
distCoeffs2 = np.array(distCoeffs2, dtype=np.float64)
srcl = cv2.imread(str(image_file_left), cv2.IMREAD_COLOR)
srcr = cv2.imread(str(image_file_right), cv2.IMREAD_COLOR)
imageSize = (srcl.shape[1], srcl.shape[0])  # (width, height)
R, _ = cv2.Rodrigues(rot)
T = np.array(trans, dtype=np.float64).reshape(3, 1)

R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
    cameraMatrix1, distCoeffs1,
    cameraMatrix2, distCoeffs2,
    imageSize, R, T,
    flags=cv2.CALIB_ZERO_DISPARITY,
    alpha=-1,
    newImageSize=(0, 0)
)

map1_x, map1_y = cv2.initUndistortRectifyMap(
    cameraMatrix1, distCoeffs1, R1, P1, imageSize, cv2.CV_16SC2
)
map2_x, map2_y = cv2.initUndistortRectifyMap(
    cameraMatrix2, distCoeffs2, R2, P2, imageSize, cv2.CV_16SC2
)

# 3. Apply maps to incoming stereo frames (run per frame)
rectified_left = cv2.remap(srcl, map1_x, map1_y, cv2.INTER_LINEAR)
rectified_right = cv2.remap(srcr, map2_x, map2_y, cv2.INTER_LINEAR)
gray_left = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
gray_right = cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)


# find pixel disparity
# SGM is traditional approach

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
pcd.transform([[1, 0, 0, 0],
               [0, -1, 0, 0],
               [0, 0, -1, 0],
               [0, 0, 0, 1]])
o3d.visualization.draw_geometries([pcd])
