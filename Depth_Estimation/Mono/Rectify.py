import numpy as np
import cv2


def Rectify(args):
    calibration_file = args.calibration_file
    image_file = args.image_file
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
    K = [[l_f[0], 0, l_c[0]], [0, l_f[1], l_c[1]], [0, 0, 1]]
    cameraMatrix1 = [[l_f[0], 0, l_c[0]], [0, l_f[1], l_c[1]], [0, 0, 1]]
    distCoeffs1 = l_k
    cameraMatrix2 = [[r_f[0], 0, r_c[0]], [0, r_f[1], r_c[1]], [0, 0, 1]]
    distCoeffs2 = r_k
    rot = np.array(rot, dtype=np.float64)
    cameraMatrix1 = np.array(cameraMatrix1, dtype=np.float64)
    distCoeffs1 = np.array(distCoeffs1, dtype=np.float64)
    cameraMatrix2 = np.array(cameraMatrix2, dtype=np.float64)
    distCoeffs2 = np.array(distCoeffs2, dtype=np.float64)
    srcl = cv2.imread(str(image_file), cv2.IMREAD_COLOR)
    imageSize = (srcl.shape[1], srcl.shape[0])  # (width, height)
    R, _ = cv2.Rodrigues(rot)
    T = np.array(trans, dtype=np.float64).reshape(3, 1) * args.baseline_scale

    R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
        cameraMatrix1,
        distCoeffs1,
        cameraMatrix2,
        distCoeffs2,
        imageSize,
        R,
        T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=-1,
        newImageSize=(0, 0),
    )
    x, y, w, h = validPixROI1

    map1_x, map1_y = cv2.initUndistortRectifyMap(
        cameraMatrix1, distCoeffs1, R1, P1, imageSize, cv2.CV_16SC2
    )
    map2_x, map2_y = cv2.initUndistortRectifyMap(
        cameraMatrix2, distCoeffs2, R2, P2, imageSize, cv2.CV_16SC2
    )

    # 3. Apply maps to incoming stereo frames (run per frame)
    rectified_left = cv2.remap(srcl, map1_x, map1_y, cv2.INTER_LINEAR)

    if w > 0 and h > 0:
        rect_left_clean = rectified_left[y : y + h, x : x + w]
        # Cropping moves the origin to (x, y), so the principal point shifts:
        # cx' = cx - x, cy' = cy - y. Q[0,3] = -cx, Q[1,3] = -cy.
        Q = Q.copy()
        Q[0, 3] += x
        Q[1, 3] += y
        P1 = P1.copy()
        P1[0, 2] -= x
        P1[1, 2] -= y
    else:
        rect_left_clean = rectified_left
        x, y, w, h = 0, 0, imageSize[0], imageSize[1]

    # Crop of the full rectified image that the outputs cover: x, y, w, h, full_w, full_h.
    crop_roi = (x, y, w, h, imageSize[0], imageSize[1])

    # Full 3x4 P2: P2[0, 3] = -fx * baseline, needed for depth -> disparity.
    return P1[:3, :3], P2, Q, rect_left_clean, crop_roi
