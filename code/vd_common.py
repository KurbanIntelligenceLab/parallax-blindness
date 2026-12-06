"""V1: helpers for learned VIDEO depth models (Video Depth Anything, DepthCrafter) on the OOD v2 twins.

Video depth models give a depth (metric variants) or an affine-invariant disparity (relative variants) for every frame, and no cameras
and no focal length. Two things are therefore needed that the 3D foundation models bring along: (1) a conversion of the raw output
to the inverse depth the paper's relief measure uses, (2) start cameras for RBA-select (refine_ba.py reads cam_quats / cam_trans).

Relief (harness measure, a6_common.plane_resid / central_mask): r = std of the plane residual of the inverse depth, divided by its
mean, over the central 80 % of pixels where the GT of the scene twin and the prediction are positive; q = r(prediction) / r(GT of the
scene twin); "read as 3D" is q > 0.5. The mean makes r sensitive to a SHIFT of the disparity, so a relative model needs a stated shift:

  conversion 'raw'     inverse depth := disparity as output (shift 0, scale irrelevant). No GT. Metric models: inverse depth := 1/depth.
  conversion 'aff'     inverse depth := a * disparity + b, (a, b) least squares to the GT inverse depth of the SCENE twin at frame 0
                       (MiDaS-style evaluation protocol). The same (a, b) is applied to the print twin of the same item (frame 0 is
                       identical in both twins). Uses GT, favours the model on the scene side; reported next to 'raw'.

RBA input (GT-free): depth_z = 1 / max(disparity, floor) for relative models (floor = 1e-3 of the frame's maximum) or the metric depth,
divided by the frame-0 median. Start cameras: essential matrix of the RAFT correspondences frame 0 -> k (constant focal), translation
scale by a 1-D grid search against the model's own frame-0 depth. cams_to_quat_trans writes them in the form refine_ba decodes
(Rk = Rm[k].T @ Rm[0], tk = Rm[k].T @ (trans0 - transk) with Rm[0] = I, trans0 = 0).
"""
import numpy as np
import cv2

from a6_common import plane_resid, central_mask, boot_ci, FLOOR


def relief_inv(inv, gt_depth, valid=None):
    """(r_pred, r_gt, n): relief of an inverse-depth map and of the GT scene depth over the same pixels (central 80 %,
    GT > 0, inverse depth > 0, optional extra mask). NaN when fewer than 100 pixels remain."""
    h, w = inv.shape
    m = central_mask(h, w) & (gt_depth > 0) & (inv > 0) & np.isfinite(inv)
    if valid is not None:
        m &= valid
    if m.sum() < 100:
        return float("nan"), float("nan"), int(m.sum())
    ginv = np.zeros_like(gt_depth, dtype=np.float64)
    np.divide(1.0, gt_depth, out=ginv, where=gt_depth > 0)
    return plane_resid(inv, m), plane_resid(ginv, m), int(m.sum())


def fit_affine(disp, gt_depth):
    """Least-squares (a, b) with a * disp + b ~ 1 / gt_depth over the central 80 % where gt > 0 (the scale-and-shift alignment of
    the video-depth benchmarks, in inverse depth). Returns (a, b)."""
    h, w = disp.shape
    m = central_mask(h, w) & (gt_depth > 0) & np.isfinite(disp)
    A = np.c_[disp[m], np.ones(m.sum())]
    coef, *_ = np.linalg.lstsq(A, 1.0 / gt_depth[m], rcond=None)
    return float(coef[0]), float(coef[1])


def inv_depth(raw, kind, conv="raw", ab=None):
    """Inverse depth of one raw output map. kind 'disp' (relative disparity) or 'depth' (metric). conv 'raw' or 'aff' (needs ab)."""
    raw = np.asarray(raw, np.float64)
    if conv == "raw":
        return raw.copy() if kind == "disp" else 1.0 / np.maximum(raw, 1e-6)
    assert conv == "aff" and ab is not None
    d = raw if kind == "disp" else 1.0 / np.maximum(raw, 1e-6)
    return ab[0] * d + ab[1]


def rba_depth(raw0, kind):
    """GT-free frame-0 depth map for refine_ba: metric depth as is; disparity -> 1 / max(disp, 1e-3 max); median 1."""
    raw0 = np.asarray(raw0, np.float64)
    if kind == "depth":
        d = np.maximum(raw0, 1e-6)
    else:
        d = 1.0 / np.maximum(raw0, 1e-3 * max(float(raw0.max()), 1e-12))
    return (d / np.median(d)).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------- cameras
def mat_to_quat(R):
    """Rotation matrix -> quaternion (x, y, z, w), the convention of refine_mc.quat_to_R."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0); w = 0.25 * s
        x, y, z = (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]); x = 0.25 * s
        y, z, w = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]); y = 0.25 * s
        x, z, w = (R[0, 1] + R[1, 0]) / s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]); z = 0.25 * s
        x, y, w = (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, (R[1, 0] - R[0, 1]) / s
    q = np.array([x, y, z, w]); return q / np.linalg.norm(q)


def cams_to_quat_trans(Rs, ts):
    """Relative cameras of frames 1..V-1 (x_k = R_k X + t_k, frame 0 = identity) -> (cam_quats [V,4], cam_trans [V,3]) cam2world as
    refine_ba.main decodes them: Rm[k] = R_k^T, trans_k = -R_k^T t_k."""
    V = len(Rs) + 1
    quats = np.zeros((V, 4)); trans = np.zeros((V, 3)); quats[0] = [0, 0, 0, 1]
    for k, (R, t) in enumerate(zip(Rs, ts), 1):
        quats[k] = mat_to_quat(R.T); trans[k] = -R.T @ t
    return quats.astype(np.float32), trans.astype(np.float32)


def init_camera(p0, q, depth_at_p0, f, c, scales=None):
    """Start camera of one frame: x_k = R X + t from the essential matrix of the correspondences p0 -> q (pixels), constant focal f,
    principal point c. The translation DIRECTION comes from the essential matrix; its length from a grid search that minimises the
    median reprojection error of the points back-projected with depth_at_p0 (the model's own frame-0 depth, z-depth).
    Returns (R, t, ok); ok False (identity rotation, small x translation) when fewer than 30 points or no essential matrix."""
    fallback = (np.eye(3), np.array([0.05, 0.0, 0.0]), False)
    if len(p0) < 30:
        return fallback
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
    E, mask = cv2.findEssentialMat(p0, q, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return fallback
    n, R, t, _ = cv2.recoverPose(E, p0, q, K, mask=mask)
    if n < 10:
        return fallback
    t = t.ravel() / max(np.linalg.norm(t), 1e-12)
    X = np.c_[(p0[:, 0] - c[0]) / f, (p0[:, 1] - c[1]) / f, np.ones(len(p0))] * depth_at_p0[:, None]
    scales = np.geomspace(1e-3, 3.0, 60) if scales is None else scales
    best = (np.inf, scales[0])
    for s in scales:
        Xk = X @ R.T + s * t
        z = np.maximum(Xk[:, 2], 1e-6)
        e = np.hypot(f * Xk[:, 0] / z + c[0] - q[:, 0], f * Xk[:, 1] / z + c[1] - q[:, 1])
        m = float(np.median(e))
        if m < best[0]:
            best = (m, s)
    return R, best[1] * t, True


def rot_angle_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))
