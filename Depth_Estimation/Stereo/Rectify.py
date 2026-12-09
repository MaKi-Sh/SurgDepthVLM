from pathlib import Path
import argparse
import numpy as np
import cv2

def rectify(args): 
    calibration_file = args.calibration_file
    image_file_left = args.image_file_left
    image_file_right = args.image_file_right
    output_path = args.output_path
    output_path.mkdir(parents=True, exist_ok=True)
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
    # Rectify images
    K =  [[l_f[0], 0, l_c[0]], [0, l_f[1], l_c[1]], [0, 0, 1]]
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
    return K, rectified_left, rectified_right, gray_left, gray_right

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration_file", type=Path, nargs="?", default=Path("./Assets/calib.txt"))
    parser.add_argument("image_file_left", type=Path, nargs="?", default=Path("./Assets/im0.png"))
    parser.add_argument("image_file_right", type=Path, nargs="?", default=Path("./Assets/im1.png"))
    parser.add_argument("output_path", type=Path, nargs="?", default=Path("./"))
    parser.add_argument("--baseline_scale", type=float, default=0.001,
                        help="multiplier converting Extrinsic-T units to the K.txt baseline unit (default: mm -> m)")
    args = parser.parse_args()

    calibration_file = args.calibration_file
    image_file_left = args.image_file_left
    image_file_right = args.image_file_right
    output_path = args.output_path
    output_path.mkdir(parents=True, exist_ok=True)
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
    # Rectify images
    K =  [[l_f[0], 0, l_c[0]], [0, l_f[1], l_c[1]], [0, 0, 1]]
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

    cv2.imwrite(str(output_path / "recleft.png"), rectified_left)
    cv2.imwrite(str(output_path / "recright.png"), rectified_right)
    cv2.imwrite(str(output_path / "grayleft.png"), gray_left)
    cv2.imwrite(str(output_path / "grayright.png"), gray_right)
    fs = cv2.FileStorage(str(output_path / "disparity_to_depth_calib.yml"), cv2.FILE_STORAGE_WRITE)
    fs.write("Q", Q)
    fs.release()

    # FoundationStereo format: line 1 = 9 values of K (row-major), line 2 = baseline.
    # Use the rectified intrinsics (P1), since depth is computed on the rectified images.
    K_out = P1[:3, :3]
    baseline = np.linalg.norm(T) * args.baseline_scale
    with open(output_path / "K.txt", "w") as f:
        f.write(" ".join(f"{v:.6f}" for v in K_out.flatten()) + "\n")
        f.write(f"{baseline:.6f}\n")
