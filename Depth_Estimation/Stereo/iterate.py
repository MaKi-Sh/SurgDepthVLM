import Rectify
import argparse
from pathlib import Path
from Classical import Disparity_SGBM
import open3d as o3d

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration_file", type=Path, nargs="?", default=Path("./Assets/calib.txt"))
    parser.add_argument("folder_left", type=Path, nargs="?", default=Path("./Assets/Left"))
    parser.add_argument("folder_right", type=Path, nargs="?", default=Path("./Assets/Right"))
    parser.add_argument("output_path", type=Path, nargs="?", default=Path("./"))
    parser.add_argument("--baseline_scale", type=float, default=0.001,
                        help="multiplier converting Extrinsic-T units to the K.txt baseline unit (default: mm -> m)")
    args = parser.parse_args()

    # All image files in the left folder, sorted so the order is predictable.
    left_images = sorted(p for p in args.folder_left.iterdir()
                         if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    for img_num, left_img in enumerate(left_images):
        # The matching right image is assumed to have the same file name.
        right_img = args.folder_right / left_img.name
        if not right_img.exists():
            print(f"Skipping {left_img.name}: no matching image in {args.folder_right}")
            continue

        # Rectify.rectify() reads args.image_file_left / args.image_file_right,
        # so point them at this pair before each call.
        args.image_file_left = left_img
        args.image_file_right = right_img

        K, rectified_left, rectified_right, gray_left, gray_right = Rectify.rectify(args)
        pcd = Disparity_SGBM.sBGM(K, rectified_left, rectified_right, gray_left, gray_right)
        o3d.io.write_point_cloud(str(args.output_path / f"disparity{img_num}.ply"), pcd)
