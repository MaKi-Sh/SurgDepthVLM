import Rectify
import argparse
from pathlib import Path
import open3d as o3d
import imageio
import cv2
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
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=None,
        help="e.g. SCARED_Stereo: loop over <dataset>/<keyframe>/ (and its video/) folders, "
        "each with its keyframe's calib.txt. Overrides --calibration_file/--image_folder/--output_path_*",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path("./Outputs"),
        help="with --dataset_root: outputs go to <output_root>/<dataset>/<keyframe>[/video]/{Disparity,PointCloud}",
    )
    parser.add_argument("--dataset_glob", default="dataset_*", help="with --dataset_root: which datasets")
    parser.add_argument("--keyframe_glob", default="keyframe_*", help="with --dataset_root: which keyframes")
    parser.add_argument(
        "--folders",
        choices=["keyframes", "video", "all"],
        default="all",
        help="with --dataset_root: keyframe pairs, video frames, or both",
    )
    parser.add_argument(
        "--scale_ref_root",
        type=Path,
        default=None,
        help="median-scale each frame's depth to a reference disparity (e.g. FoundationStereo outputs). "
        "With --dataset_root: a root with the same layout as --output_root "
        "(<root>/<dataset>/<keyframe>[/video]/Disparity/disparityN.tiff); otherwise the Disparity folder itself",
    )
    args = parser.parse_args()

    # Outer loop: (calibration file, image folder, disparity output, point cloud output,
    # reference disparity folder or None) per folder.
    if args.dataset_root is None:
        jobs = [(args.calibration_file, args.image_folder, args.output_path_disp, args.output_path_pcd,
                 args.scale_ref_root)]
    else:
        jobs = []
        for kf in sorted(args.dataset_root.glob(f"{args.dataset_glob}/{args.keyframe_glob}")):
            subdirs = {"keyframes": [kf], "video": [kf / "video"], "all": [kf, kf / "video"]}[args.folders]
            for d in subdirs:
                if (d / "Left").is_dir():
                    rel = d.relative_to(args.dataset_root)
                    out = args.output_root / rel
                    ref = args.scale_ref_root / rel / "Disparity" if args.scale_ref_root else None
                    jobs.append((kf / "calib.txt", d / "Left", out / "Disparity", out / "PointCloud", ref))

    model = torch.hub.load("yvanyin/metric3d", "metric3d_vit_giant2", pretrain=True)
    for folder_num, (calib, image_folder, out_disp, out_pcd, ref_folder) in enumerate(jobs):
        args.calibration_file = calib
        args.output_path_disp = out_disp
        args.output_path_pcd = out_pcd
        args.output_path_disp.mkdir(parents=True, exist_ok=True)
        args.output_path_pcd.mkdir(parents=True, exist_ok=True)
        if ref_folder is not None:
            scale_log = args.output_path_disp / "scale_factors.txt"
            scale_log.write_text(f"# depth multiplied by median(reference)/median(Metric3D); reference: {ref_folder}\n"
                                 "img_num image scale_factor\n")

        # All image files in the folder, sorted so the order is predictable.
        images = sorted(
            p
            for p in image_folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        name = image_folder.parent.relative_to(args.dataset_root) if args.dataset_root else "Processing images"
        desc = f"[{folder_num + 1}/{len(jobs)}] {name}"

        # Inner loop: images in this folder.
        for img_num, img in enumerate(tqdm(images, desc=desc)):
            args.image_file = img
            P1, P2, Q, rect_clean, crop_roi = Rectify.Rectify(args)
            if img_num == 0:
                # Same calibration and image size for the whole folder, so save the crop once.
                # Outputs cover the full rectified image's [y:y+h, x:x+w] (Stereo outputs are full size).
                (args.output_path_disp / "crop_roi.txt").write_text(
                    "x y w h full_width full_height\n" + " ".join(map(str, crop_roi)) + "\n"
                )
            ref_disp = None
            if ref_folder is not None:
                # Same frame number = same image (both pipelines sort the same Left folder).
                ref_file = ref_folder / f"disparity{img_num}.tiff"
                if not ref_file.exists():
                    tqdm.write(f"Skipping {img.name}: no reference disparity {ref_file}")
                    continue
                x, y, w, h = crop_roi[:4]
                ref_disp = cv2.imread(str(ref_file), cv2.IMREAD_UNCHANGED)[y : y + h, x : x + w]
            pcd, disparity, scale_factor = metric_3d_inference.inference(
                args, rect_clean, Q, P1, P2, model, ref_disp=ref_disp
            )
            if ref_folder is not None:
                with scale_log.open("a") as f:
                    f.write(f"{img_num} {img.name} {scale_factor:.6f}\n")

            imageio.imwrite(
                str(args.output_path_disp / f"disparity{img_num}.tiff"), disparity
            )
            ok = o3d.io.write_point_cloud(
                str(args.output_path_pcd / f"pointcloud{img_num}.pcd"), pcd
            )
            if not ok:
                tqdm.write(f"Failed to write point cloud for {img.name}")


if __name__ == "__main__":
    metric3d()
