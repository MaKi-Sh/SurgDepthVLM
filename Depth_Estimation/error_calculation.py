import numpy as np
import argparse
import csv
import argparse
from pathlib import Path
import imageio.v3 as iio
import numpy as np

DISP_EXTS = {".tiff", ".tif", ".png", ".npy"}


def load(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    return iio.imread(path).astype(np.float32)


def find_pairs(gt_root: Path, pred_root: Path):
    """Yield (relative_path, gt_path, pred_path) for files present in both trees."""
    for gt_path in sorted(gt_root.rglob("*")):
        if not (gt_path.is_file() and gt_path.suffix.lower() in DISP_EXTS):
            continue
        rel = gt_path.relative_to(gt_root)
        pred_path = pred_root / rel
        if pred_path.exists():
            yield rel, gt_path, pred_path
        else:
            print(f"Missing prediction for {rel}")


def metrics(pred_disp, gt_disp, min_disp=0.0, max_disp=None):
    pred = pred_disp.astype(np.float32)
    gt = gt_disp.astype(np.float32)
    gt_valid = (gt > min_disp) & np.isfinite(gt)
    if max_disp is not None:
        gt_valid &= gt <= max_disp
    valid_mask = gt_valid & np.isfinite(pred) & (pred > 0)
    # % of pixels that have ground truth but no prediction (method left them invalid / filtered out)
    n_gt = np.count_nonzero(gt_valid)
    skipped_pct = (
        100.0 * (n_gt - np.count_nonzero(valid_mask)) / n_gt if n_gt else float("nan")
    )
    if not np.any(valid_mask):
        return (float("nan"),) * 4 + (float(skipped_pct),)
    valid_pred = pred[valid_mask]
    valid_gt = gt[valid_mask]
    abs_diff = np.abs(valid_pred - valid_gt)
    mae = np.mean(abs_diff)
    abs_rel = np.mean(np.abs(valid_gt - valid_pred) / valid_gt)
    mse = np.mean((valid_pred - valid_gt) ** 2)
    rmse = np.sqrt(mse)
    ratio = np.maximum(valid_pred / valid_gt, valid_gt / valid_pred)
    delta_110 = np.mean(ratio < 1.10) * 100.0
    return float(mae), float(abs_rel), float(rmse), float(delta_110), float(skipped_pct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_root", type=Path, required=True)
    parser.add_argument("--pred_root", type=Path, required=True)
    parser.add_argument("--out_csv", type=Path, default=Path("metrics_per_image.csv"))
    parser.add_argument("--max_disp", type=float, default=None)
    args = parser.parse_args()
    fields = [
        "path",
        "dataset",
        "keyframe",
        "frame",
        "mae",
        "abs_rel",
        "rmse",
        "delta_110",
        "skipped_pct",
    ]
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rel, gt_path, pred_path in find_pairs(args.gt_root, args.pred_root):
            gt = load(gt_path)
            pred = load(pred_path)
            if pred.shape != gt.shape:
                print(f"Shape mismatch for {rel}: pred {pred.shape} vs gt {gt.shape}")
                continue
            parts = (
                rel.parts
            )  # e.g. ('dataset_1', 'keyframe_2', 'data', 'disparity', '000123.tiff')
            mae, abs_rel, rmse, delta_110, skipped_pct = metrics(
                pred, gt, max_disp=args.max_disp
            )
            writer.writerow(
                {
                    "path": str(rel),
                    "dataset": parts[0] if len(parts) > 1 else "",
                    "keyframe": parts[1] if len(parts) > 2 else "",
                    "frame": rel.stem,
                    "mae": mae,
                    "abs_rel": abs_rel,
                    "rmse": rmse,
                    "delta_110": delta_110,
                    "skipped_pct": skipped_pct,
                }
            )
            f.flush()
