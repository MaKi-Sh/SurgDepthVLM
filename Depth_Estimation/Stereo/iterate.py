import Rectify
import os
import argparse
from pathlib import Path
from Classical import Disparity_SGBM
import open3d as o3d
import imageio
from Deep_Learning import Triangulate_deeplearning
from tqdm import tqdm

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pcd"}


def classical():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calibration_file", type=Path, nargs="?", default=Path("./Assets/calib.txt")
    )
    parser.add_argument(
        "--folder_left", type=Path, nargs="?", default=Path("./Assets/Left")
    )
    parser.add_argument(
        "--folder_right", type=Path, nargs="?", default=Path("./Assets/Right")
    )
    parser.add_argument(
        "--output_path_disp", type=Path, nargs="?", default=Path("./Outputs/Disparity")
    )
    parser.add_argument(
        "--output_path_pcd", type=Path, default=Path("./Outputs/PointCloud")
    )
    parser.add_argument(
        "--baseline_scale",
        type=float,
        default=0.001,
        help="multiplier converting Extrinsic-T units to the K.txt baseline unit (default: mm -> m)",
    )
    parser.add_argument(
        "--z_far", default=10, type=float, help="max depth to clip in point cloud"
    )
    parser.add_argument(
        "--denoise_cloud",
        type=int,
        default=1,
        help="whether to denoise the point cloud",
    )
    parser.add_argument(
        "--denoise_nb_points",
        type=int,
        default=30,
        help="number of points to consider for radius outlier removal",
    )
    parser.add_argument(
        "--denoise_radius",
        type=float,
        default=0.03,
        help="radius to use for outlier removal",
    )
    args = parser.parse_args()

    # All image files in the left folder, sorted so the order is predictable.
    left_images = sorted(
        p
        for p in args.folder_left.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    for img_num, left_img in enumerate(tqdm(left_images, desc="Processing images")):
        # The matching right image is assumed to have the same file name.
        right_img = args.folder_right / left_img.name
        if not right_img.exists():
            tqdm.write(
                f"Skipping {left_img.name}: no matching image in {args.folder_right}"
            )
            continue
        # Rectify.rectify() reads args.image_file_left / args.image_file_right,
        # so point them at this pair before each call.
        args.image_file_left = left_img
        args.image_file_right = right_img
        K, Q, rectified_left, rectified_right, gray_left, gray_right = Rectify.Rectify(
            args
        )
        pcd, disparity = Disparity_SGBM.sGBM(
            K, Q, rectified_left, rectified_right, gray_left, gray_right, args
        )
        imageio.imwrite(
            str(args.output_path_disp / f"disparity{img_num}.tiff"), disparity
        )
        o3d.io.write_point_cloud(
            str(args.output_path_pcd / f"pointcloud{img_num}.pcd"), pcd
        )


def deeplearning():
    code_dir = os.path.dirname(os.path.realpath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calibration_file", type=Path, nargs="?", default=Path("./Assets/calib.txt")
    )
    parser.add_argument(
        "--folder_left", type=Path, nargs="?", default=Path("./Assets/Left")
    )
    parser.add_argument(
        "--folder_right", type=Path, nargs="?", default=Path("./Assets/Right")
    )
    parser.add_argument(
        "--output_path_disp", type=Path, nargs="?", default=Path("./Outputs/Disparity")
    )
    parser.add_argument(
        "--output_path_pcd", type=Path, default=Path("./Outputs/PointCloud")
    )
    parser.add_argument(
        "--baseline_scale",
        type=float,
        default=0.001,
        help="multiplier converting Extrinsic-T units to the K.txt baseline unit (default: mm -> m)",
    )
    parser.add_argument(
        "--left_file", default=f"{code_dir}/../Assets/im0.png", type=str
    )
    parser.add_argument(
        "--right_file", default=f"{code_dir}/../Assets/im1.png", type=str
    )
    parser.add_argument(
        "--ckpt_dir",
        default=f"{code_dir}/../pretrained_models/model_best_bp2.pth",
        type=str,
        help="pretrained model path",
    )
    parser.add_argument(
        "--out_dir_disparity",
        default=f"{code_dir}/../Tests/",
        type=str,
        help="the directory to save results",
    )
    parser.add_argument(
        "--out_dir_pcd",
        default=f"{code_dir}/../Tests/",
        type=str,
        help="the directory to save results",
    )
    parser.add_argument(
        "--scale",
        default=1,
        type=float,
        help="downsize the image by scale, must be <=1",
    )
    parser.add_argument(
        "--hiera",
        default=0,
        type=int,
        help="hierarchical inference (only needed for high-resolution images (>1K))",
    )
    parser.add_argument(
        "--z_far", default=10, type=float, help="max depth to clip in point cloud"
    )
    parser.add_argument(
        "--valid_iters",
        type=int,
        default=32,
        help="number of flow-field updates during forward pass",
    )
    parser.add_argument("--get_pc", type=int, default=1, help="save point cloud output")
    parser.add_argument(
        "--remove_invisible",
        default=1,
        type=int,
        help="remove non-overlapping observations between left and right images from point cloud, so the remaining points are more reliable",
    )
    parser.add_argument(
        "--denoise_cloud",
        type=int,
        default=1,
        help="whether to denoise the point cloud",
    )
    parser.add_argument(
        "--denoise_nb_points",
        type=int,
        default=30,
        help="number of points to consider for radius outlier removal",
    )
    parser.add_argument(
        "--denoise_radius",
        type=float,
        default=0.03,
        help="radius to use for outlier removal",
    )
    args = parser.parse_args()
    # All image files in the left folder, sorted so the order is predictable.
    left_images = sorted(
        p
        for p in args.folder_left.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for img_num, left_img in enumerate(tqdm(left_images, desc="Processing images")):
        # The matching right image is assumed to have the same file name.
        right_img = args.folder_right / left_img.name
        if not right_img.exists():
            tqdm.write(
                f"Skipping {left_img.name}: no matching image in {args.folder_right}"
            )
            continue
        # Rectify.rectify() reads args.image_file_left / args.image_file_right,
        # so point them at this pair before each call.
        args.image_file_left = left_img
        args.image_file_right = right_img
        K, Q, rectified_left, rectified_right, gray_left, gray_right = Rectify.Rectify(
            args
        )
        pcd, disparity = Triangulate_deeplearning.deep_learning(
            K, Q, args.scale, rectified_left, rectified_right, args
        )
        imageio.imwrite(
            str(args.output_path_disp / f"disparity{img_num}.tiff"), disparity
        )
        o3d.io.write_point_cloud(
            str(args.output_path_pcd / f"pointcloud{img_num}.pcd"), pcd
        )


if __name__ == "__main__":
    classical()
