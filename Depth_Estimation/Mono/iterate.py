import Rectify
import argparse
from pathlib import Path
import open3d as o3d
import imageio
import metric_3d_inference
from tqdm import tqdm
import torch

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def metric3d():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calibration_file", type=Path, nargs="?", default=Path("./Assets/calib.txt")
    )
    parser.add_argument(
        "--image_folder", type=Path, nargs="?", default=Path("./Assets/Left")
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

    args.output_path_disp.mkdir(parents=True, exist_ok=True)
    args.output_path_pcd.mkdir(parents=True, exist_ok=True)

    # All image files in the left folder, sorted so the order is predictable.
    images = sorted(
        p
        for p in args.image_folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    model = torch.hub.load("yvanyin/metric3d", "metric3d_vit_giant2", pretrain=True)
    for img_num, img in enumerate(tqdm(images, desc="Processing images")):
        args.image_file = img
        P1, P2, Q, rect_clean = Rectify.Rectify(args)
        pcd, disparity = metric_3d_inference.inference(
            args, rect_clean, Q, P1, P2, model
        )

        imageio.imwrite(
            str(args.output_path_disp / f"disparity{img_num}.tiff"), disparity
        )
        ok = o3d.io.write_point_cloud(
            str(args.output_path_pcd / f"pointcloud{img_num}.pcd"), pcd
        )
        if not ok:
            print(f"Failed to write point cloud for {img.name}")


if __name__ == "__main__":
    metric3d()
