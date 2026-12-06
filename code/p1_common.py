"""P1 (relief calibration pilot): shared helpers. Loading real-scene windows (f1_ood_v2 / f1_ooddev scene items:
4 real frames, sensor GT depth for every frame, GT cameras in meta.json), model outputs (run_models.py npz), depth and
camera metrics, and the smooth region basis used by the correction families.

Conventions. GT cams: x_k = R_cw X + t_cw in frame-0 coordinates (frame 0 = identity). Model cams: cam2world quaternion /
translation per frame; the relative camera of frame k is R_k = R_m[k]^T R_m[0], t_k = R_m[k]^T (c_0 - c_k) (refine_ba.py).
"""
import ast, json, os
import numpy as np
from refine_mc import quat_to_R

S = "<scratch_root>"
R_ROOT = "<project_root>"


def key_of(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def load_gt(sd):
    m = json.load(open(os.path.join(sd, "meta.json")))
    cs = m["cams"] if isinstance(m["cams"], list) else ast.literal_eval(m["cams"])
    K = np.array(m["K"] if isinstance(m["K"], list) else ast.literal_eval(m["K"]), dtype=np.float64)
    D = np.load(os.path.join(sd, "gt_depth.npz"))["depth"].astype(np.float32)
    cams = [(np.array(c["R_cw"], dtype=np.float64), np.array(c["t_cw"], dtype=np.float64)) for c in cs]
    return D, K, cams, m


def model_rel_cams(z):
    Rm = [quat_to_R(q) for q in z["cam_quats"].astype(np.float64)]
    ct = z["cam_trans"].astype(np.float64)
    return [(Rm[k].T @ Rm[0], Rm[k].T @ (ct[0] - ct[k])) for k in range(len(Rm))]


def rot_err(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))


def tdir_err(t, tg):
    nt, ng = np.linalg.norm(t), np.linalg.norm(tg)
    if nt < 1e-12 or ng < 1e-12:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(t @ tg / nt / ng, -1, 1))))


def cam_errors(cams, gt):
    """Per frame k >= 1: rotation error (deg), translation-direction error (deg)."""
    return [(rot_err(cams[k][0], gt[k][0]), tdir_err(cams[k][1], gt[k][1])) for k in range(1, len(gt))]


def depth_metrics(D, G, align="median", mask=None):
    """AbsRel, delta<1.25 after per-frame alignment: 'median' scale, or 'lsq' scale+shift in depth (Depth-Anything style
    is in disparity; we report depth-space scale+shift as in video-depth benchmarks), 'none'."""
    m = (G > 1e-3) & np.isfinite(D) & (D > 1e-6)
    if mask is not None:
        m &= mask
    if m.sum() < 100:
        return np.nan, np.nan
    d, g = D[m].astype(np.float64), G[m].astype(np.float64)
    if align == "median":
        d = d * np.median(g) / np.median(d)
    elif align == "lsq":
        A = np.c_[d, np.ones_like(d)]
        a, b = np.linalg.lstsq(A, g, rcond=None)[0]
        d = np.maximum(a * d + b, 1e-6)
    ar = float(np.mean(np.abs(d - g) / g))
    dl = float(np.mean(np.maximum(d / g, g / d) < 1.25))
    return ar, dl


def hat_basis(h, w, n):
    """n x n bilinear 'hat' (tent) functions on the image: [n*n, h, w], a partition of unity (smooth region weights)."""
    if n <= 1:
        return np.ones((1, h, w))
    ys = np.linspace(0, n - 1, h); xs = np.linspace(0, n - 1, w)
    by = np.maximum(0, 1 - np.abs(ys[None, :] - np.arange(n)[:, None]))     # [n, h]
    bx = np.maximum(0, 1 - np.abs(xs[None, :] - np.arange(n)[:, None]))     # [n, w]
    return (by[:, None, :, None] * bx[None, :, None, :]).reshape(n * n, h, w)


def hat_basis_pts(x, y, h, w, n):
    """hat_basis evaluated at pixel coordinates (x, y): [N, n*n]."""
    if n <= 1:
        return np.ones((len(x), 1))
    ty = y / (h - 1) * (n - 1); tx = x / (w - 1) * (n - 1)
    by = np.maximum(0, 1 - np.abs(ty[:, None] - np.arange(n)[None]))
    bx = np.maximum(0, 1 - np.abs(tx[:, None] - np.arange(n)[None]))
    return (by[:, :, None] * bx[:, None, :]).reshape(len(x), n * n)
