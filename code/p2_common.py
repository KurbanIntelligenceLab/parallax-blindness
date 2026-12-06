"""P2 shared helpers: ground-truth correspondences at VGGT patch centres, robust homography fits, sequence metadata."""
import json, os
import numpy as np
import cv2

PATCH = 14


def patch_centres(res=518):
    g = res // PATCH
    jj, ii = np.meshgrid(np.arange(g), np.arange(g))
    return np.stack([jj.ravel() * PATCH + (PATCH - 1) / 2, ii.ravel() * PATCH + (PATCH - 1) / 2], 1)    # [P, 2] (x, y)


def bilinear(D, xy):
    h, w = D.shape
    x, y = np.clip(xy[:, 0], 0, w - 1.001), np.clip(xy[:, 1], 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - x0, y - y0
    d = [D[y0, x0], D[y0, x0 + 1], D[y0 + 1, x0], D[y0 + 1, x0 + 1]]
    out = (1 - fx) * (1 - fy) * d[0] + fx * (1 - fy) * d[1] + (1 - fx) * fy * d[2] + fx * fy * d[3]
    bad = np.any([~np.isfinite(t) | (t <= 0) for t in d], 0)
    out[bad] = np.nan
    return out


def gt_corr(seq_dir, xy0=None, occ_tol=0.05):
    """GT correspondences frame 0 -> k at points xy0 (default: patch centres) from gt_depth[0] and meta cams.
    Returns meta, K, xy0 [P,2], xyk [K-1, P, 2], valid [K-1, P] (finite depth, inside, not occluded by gt_depth[k])."""
    m = json.load(open(os.path.join(seq_dir, "meta.json")))
    D = np.load(os.path.join(seq_dir, "gt_depth.npz"))["depth"].astype(np.float64)
    K = np.array(m["K"], dtype=np.float64)
    xy0 = patch_centres(D.shape[1]) if xy0 is None else xy0
    d0 = bilinear(D[0], xy0)
    X = (np.linalg.inv(K) @ np.c_[xy0, np.ones(len(xy0))].T).T * d0[:, None]
    out, val = [], []
    for k in range(1, len(m["cams"])):
        R = np.array(m["cams"][k]["R_cw"]); t = np.array(m["cams"][k]["t_cw"])
        Xk = X @ R.T + t
        p = Xk @ K.T; z = p[:, 2]; xy = p[:, :2] / np.where(np.abs(z) > 1e-9, z, np.nan)[:, None]
        h, w = D.shape[1:]
        ok = np.isfinite(d0) & (z > 0) & (xy[:, 0] >= 0) & (xy[:, 0] <= w - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= h - 1)
        dk = bilinear(D[k], np.where(ok[:, None], xy, 0))
        occl = np.isfinite(dk) & (np.abs(z - dk) > occ_tol * dk)
        out.append(xy); val.append(ok & ~occl)
    return m, K, xy0, np.stack(out), np.stack(val)


def homography_residual(p0, p1, thr=3.0):
    """RANSAC homography p0 -> p1 refined on inliers (LS); returns H and the per-point transfer residual (px)."""
    if len(p0) < 8:
        return None, np.full(len(p0), np.nan)
    H, mk = cv2.findHomography(p0, p1, cv2.RANSAC, thr, maxIters=2000, confidence=0.999)
    if H is None:
        return None, np.full(len(p0), np.nan)
    inl = mk.ravel().astype(bool)
    if inl.sum() >= 8:
        H2, _ = cv2.findHomography(p0[inl], p1[inl], 0)
        H = H2 if H2 is not None else H
    e = np.linalg.norm(cv2.perspectiveTransform(p0[:, None].astype(np.float64), H)[:, 0] - p1, axis=1)
    return H, e


def seq_info(seq_dir):
    p = seq_dir.rstrip("/").split("/")
    return {"cls": p[-3], "s": float(p[-2][1:]), "name": p[-1], "rec": p[-1].rsplit("_", 1)[0]}
