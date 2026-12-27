dependencies = ["torch", "torchvision"]
import os
import torch
import open3d as o3d

try:
    from mmcv.utils import Config
except:
    from mmengine import Config

from mono.model.monodepth_model import get_configured_monodepth_model

metric3d_dir = os.path.dirname(__file__)

MODEL_TYPE = {
    "ConvNeXt-Tiny": {
        "cfg_file": f"{metric3d_dir}/mono/configs/HourglassDecoder/convtiny.0.3_150.py",
        "ckpt_file": "https://huggingface.co/JUGGHM/Metric3D/resolve/main/convtiny_hourglass_v1.pth",
    },
    "ConvNeXt-Large": {
        "cfg_file": f"{metric3d_dir}/mono/configs/HourglassDecoder/convlarge.0.3_150.py",
        "ckpt_file": "https://huggingface.co/JUGGHM/Metric3D/resolve/main/convlarge_hourglass_0.3_150_step750k_v1.1.pth",
    },
    "ViT-Small": {
        "cfg_file": f"{metric3d_dir}/mono/configs/HourglassDecoder/vit.raft5.small.py",
        "ckpt_file": "https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_small_800k.pth",
    },
    "ViT-Large": {
        "cfg_file": f"{metric3d_dir}/mono/configs/HourglassDecoder/vit.raft5.large.py",
        "ckpt_file": "https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_large_800k.pth",
    },
    "ViT-giant2": {
        "cfg_file": f"{metric3d_dir}/mono/configs/HourglassDecoder/vit.raft5.giant2.py",
        "ckpt_file": "https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_giant2_800k.pth",
    },
}


def metric3d_convnext_tiny(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ConvNeXt-Large backbone and Hourglass-Decoder head.
    For usage examples, refer to: https://github.com/YvanYin/Metric3D/blob/main/hubconf.py
    Args:
      pretrain (bool): whether to load pretrained weights.
    Returns:
      model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE["ConvNeXt-Tiny"]["cfg_file"]
    ckpt_file = MODEL_TYPE["ConvNeXt-Tiny"]["ckpt_file"]

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)["model_state_dict"],
            strict=False,
        )
    return model


def metric3d_convnext_large(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ConvNeXt-Large backbone and Hourglass-Decoder head.
    For usage examples, refer to: https://github.com/YvanYin/Metric3D/blob/main/hubconf.py
    Args:
      pretrain (bool): whether to load pretrained weights.
    Returns:
      model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE["ConvNeXt-Large"]["cfg_file"]
    ckpt_file = MODEL_TYPE["ConvNeXt-Large"]["ckpt_file"]

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)["model_state_dict"],
            strict=False,
        )
    return model


def metric3d_vit_small(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ViT-Small backbone and RAFT-4iter head.
    For usage examples, refer to: https://github.com/YvanYin/Metric3D/blob/main/hubconf.py
    Args:
      pretrain (bool): whether to load pretrained weights.
    Returns:
      model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE["ViT-Small"]["cfg_file"]
    ckpt_file = MODEL_TYPE["ViT-Small"]["ckpt_file"]

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)["model_state_dict"],
            strict=False,
        )
    return model


def metric3d_vit_large(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ViT-Large backbone and RAFT-8iter head.
    For usage examples, refer to: https://github.com/YvanYin/Metric3D/blob/main/hubconf.py
    Args:
      pretrain (bool): whether to load pretrained weights.
    Returns:
      model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE["ViT-Large"]["cfg_file"]
    ckpt_file = MODEL_TYPE["ViT-Large"]["ckpt_file"]

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)["model_state_dict"],
            strict=False,
        )
    return model


def metric3d_vit_giant2(pretrain=False, **kwargs):
    """
    Return a Metric3D model with ViT-Giant2 backbone and RAFT-8iter head.
    For usage examples, refer to: https://github.com/YvanYin/Metric3D/blob/main/hubconf.py
    Args:
      pretrain (bool): whether to load pretrained weights.
    Returns:
      model (nn.Module): a Metric3D model.
    """
    cfg_file = MODEL_TYPE["ViT-giant2"]["cfg_file"]
    ckpt_file = MODEL_TYPE["ViT-giant2"]["ckpt_file"]

    cfg = Config.fromfile(cfg_file)
    model = get_configured_monodepth_model(cfg)
    if pretrain:
        model.load_state_dict(
            torch.hub.load_state_dict_from_url(ckpt_file)["model_state_dict"],
            strict=False,
        )
    return model


import cv2
import numpy as np


def inference(args, rect_image, Q, P1, P2, model, ref_disp=None):
    # ref_disp: optional reference disparity (px, 0 = invalid) on the same grid as rect_image,
    # e.g. FoundationStereo's output cropped by crop_roi. If given, the predicted depth is
    # median-scaled to match it. Returns (pcd, disparity, scale_factor).
    # rect_image is the rectified left image as a BGR array (from Rectify).
    rectified_left = rect_image
    rgb_origin = np.ascontiguousarray(rectified_left[:, :, ::-1])
    #### ajust input size to fit pretrained model
    # keep ratio resize
    input_size = (616, 1064)  # for vit model
    # input_size = (544, 1216) # for convnext model
    h, w = rgb_origin.shape[:2]
    scale = min(input_size[0] / h, input_size[1] / w)
    rgb = cv2.resize(
        rgb_origin, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR
    )
    # remember to scale intrinsic, hold depth
    # [fx, fy, cx, cy] from the 3x3 rectified K
    intrinsic = [
        P1[0, 0] * scale,
        P1[1, 1] * scale,
        P1[0, 2] * scale,
        P1[1, 2] * scale,
    ]
    # padding to input_size
    padding = [123.675, 116.28, 103.53]
    h, w = rgb.shape[:2]
    pad_h = input_size[0] - h
    pad_w = input_size[1] - w
    pad_h_half = pad_h // 2
    pad_w_half = pad_w // 2
    rgb = cv2.copyMakeBorder(
        rgb,
        pad_h_half,
        pad_h - pad_h_half,
        pad_w_half,
        pad_w - pad_w_half,
        cv2.BORDER_CONSTANT,
        value=padding,
    )
    pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]

    #### normalize
    mean = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
    std = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]
    rgb = torch.from_numpy(rgb.transpose((2, 0, 1))).float()
    rgb = torch.div((rgb - mean), std)
    rgb = rgb[None, :, :, :].cuda()

    ###################### canonical camera space ######################
    # inference
    model.cuda().eval()
    with torch.no_grad():
        pred_depth, confidence, output_dict = model.inference({"input": rgb})

    # un pad
    pred_depth = pred_depth.squeeze()
    pred_depth = pred_depth[
        pad_info[0] : pred_depth.shape[0] - pad_info[1],
        pad_info[2] : pred_depth.shape[1] - pad_info[3],
    ]

    # upsample to original size
    pred_depth = torch.nn.functional.interpolate(
        pred_depth[None, None, :, :], rgb_origin.shape[:2], mode="bilinear"
    ).squeeze()
    ###################### canonical camera space ######################

    #### de-canonical transform
    canonical_to_real_scale = (
        intrinsic[0] / 1000.0
    )  # 1000.0 is the focal length of canonical camera
    pred_depth = pred_depth * canonical_to_real_scale  # now the depth is metric
    pred_depth = torch.clamp(pred_depth, 0, 300)

    # Metric3D depth is in metres. Express it in the same unit as the baseline in P2/Q
    # (Extrinsic-T is in mm, scaled by baseline_scale: 1 -> mm, 0.001 -> m), so that the
    # disparity is in px and the point cloud comes out in that unit, as in Stereo.
    pred_depth = pred_depth * (1000.0 * args.baseline_scale)

    # depth -> disparity (px): d = fx * B / Z, with P2[0, 3] = -fx * B
    depth = pred_depth.cpu().numpy().astype(np.float32)
    fx_baseline = abs(float(P2[0, 3]))

    # Median scaling: Metric3D's absolute scale is unreliable on endoscopy, so match the
    # median depth of the reference over pixels valid in both.
    scale_factor = 1.0
    if ref_disp is not None:
        both = (ref_disp > 0) & (depth > 0)
        if both.sum() < 100:
            raise ValueError("too few valid reference pixels for median scaling")
        ref_depth = fx_baseline / ref_disp[both]
        scale_factor = float(np.median(ref_depth) / np.median(depth[both]))
        depth = depth * scale_factor

    valid = depth > 0
    disparity = np.zeros_like(depth, dtype=np.float32)
    disparity[valid] = fx_baseline / depth[valid]
    disp_norm = np.zeros(disparity.shape, np.uint8)
    if valid.any():
        lo, hi = disparity[valid].min(), disparity[valid].max()
        disp_norm[valid] = ((disparity[valid] - lo) / max(hi - lo, 1e-6) * 255).astype(
            np.uint8
        )
    disp_color = cv2.applyColorMap(disp_norm, cv2.COLORMAP_TURBO)
    disp_color[~valid] = 0
    vis = np.concatenate(
        [
            cv2.cvtColor(rectified_left, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(disp_color, cv2.COLOR_BGR2RGB),
        ],
        axis=1,
    )

    point_cloud = cv2.reprojectImageTo3D(disparity, Q)
    h, w = point_cloud.shape[:2]
    colors = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2RGB)
    mask = valid & np.isfinite(point_cloud).all(axis=2)
    valid_points = point_cloud[mask]
    valid_colors = colors[mask] / 255.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(valid_points)
    pcd.colors = o3d.utility.Vector3dVector(valid_colors)
    keep_mask = (np.asarray(pcd.points)[:, 2] > 0) & (
        np.asarray(pcd.points)[:, 2] <= args.z_far
    )
    keep_ids = np.arange(len(np.asarray(pcd.points)))[keep_mask]
    pcd = pcd.select_by_index(keep_ids)

    if args.denoise_cloud:
        cl, ind = pcd.remove_radius_outlier(
            nb_points=args.denoise_nb_points, radius=args.denoise_radius
        )
        pcd = pcd.select_by_index(ind)
    pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    # raw disparity in px, 0 = invalid (same format as Stereo)
    disparity_out = np.where(valid, disparity, 0).astype(np.float32)
    return pcd, disparity_out, scale_factor
