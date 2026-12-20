import open3d as o3d
import argparse
import numpy as np 
from pathlib import Path
if __name__ == "__main__": 
    parser = argparse.ArgumentParser()
    parser.add_argument("--disparity_path", type=str, nargs="?", default=str(Path(__file__).resolve().parent / "Outputs" / "PointCloud" / "pointcloud0.pcd"))
    args = parser.parse_args()
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    pcd = o3d.io.read_point_cloud(args.disparity_path)
    if pcd.is_empty():
        raise FileNotFoundError(f"Could not read point cloud from {args.disparity_path}")
    vis.add_geometry(pcd)
    vis.get_render_option().point_size = 1.0
    vis.get_render_option().background_color = np.array([0.5, 0.5, 0.5])
    vis.run()
    vis.destroy_window()
