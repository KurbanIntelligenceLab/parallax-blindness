"""Optical flow for the figures: RAFT (torchvision raft_large, weights C_T_SKHT_V2) between frame 0 and frame k of a
4-frame window, computed once on this Mac (CPU) and cached in ../data/flow_cache/<tag>_k<k>.npz.

The paper's method uses RAFT flow (Sec. 4.2); the figures show RAFT flow too, but computed here with torchvision's
RAFT weights, not the pipeline's run on the cluster, so the arrows are an illustration of the measured motion, not the
pipeline's stored correspondences. Used by the figure scripts for the arrow overlays only; no number in the paper is
read from these flows.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "data", "flow_cache")


def raft_flow(img0, imgk, tag, k):
    """Dense flow (H, W, 2) from img0 to imgk (uint8 RGB arrays of the same size), cached by (tag, k)."""
    fn = os.path.join(CACHE, f"{tag}_k{k}.npz")
    if os.path.exists(fn):
        return np.load(fn)["flow"]
    import torch
    import torch.nn.functional as F
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    w = Raft_Large_Weights.C_T_SKHT_V2
    model = raft_large(weights=w, progress=False).eval()
    h, wd = img0.shape[:2]
    H8, W8 = (h + 7) // 8 * 8, (wd + 7) // 8 * 8
    def prep(im):
        t = torch.from_numpy(np.ascontiguousarray(im[..., :3])).permute(2, 0, 1).float()[None] / 255.0
        t = 2 * t - 1                                     # RAFT weights expect [-1, 1]
        return F.interpolate(t, size=(H8, W8), mode="bilinear", align_corners=False)
    with torch.no_grad():
        fl = model(prep(img0), prep(imgk))[-1]            # (1, 2, H8, W8)
    fl = F.interpolate(fl, size=(h, wd), mode="bilinear", align_corners=False)[0]
    fl[0] *= wd / W8
    fl[1] *= h / H8
    flow = fl.permute(1, 2, 0).numpy().astype(np.float32)
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(fn, flow=flow)
    return flow


def homography_residual(flow, step=4, mask=None):
    """Residual of the flow after the best homography (least squares on the sampled points): the parallax field.
    Returns (points (N, 2), flow (N, 2), residual (N, 2))."""
    import cv2
    h, w = flow.shape[:2]
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    p0 = np.c_[xx.ravel(), yy.ravel()].astype(np.float64)
    f = flow[yy, xx].reshape(-1, 2).astype(np.float64)
    ok = np.isfinite(f).all(1)
    if mask is not None:
        ok &= mask[yy, xx].ravel()
    p0, f = p0[ok], f[ok]
    Hm, inl = cv2.findHomography(p0.astype(np.float32), (p0 + f).astype(np.float32), cv2.RANSAC, 3.0)
    pred = cv2.perspectiveTransform(p0[None].astype(np.float32), Hm)[0]
    return p0, f, (p0 + f) - pred
