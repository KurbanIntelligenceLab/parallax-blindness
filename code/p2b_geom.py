"""P2b: geometry shared by the Method-2 evaluation harness (numpy only).

Conventions: world-to-camera extrinsics E [3, 4] (OpenCV, x_cam = R X + t); intrinsics K [3, 3]; pixel (x, y) = (column,
row) with integer coordinates at pixel centres (VGGT convention); all model quantities live on the model grid (the
518 x 518 square-padded frame of VGGT's demo loader). Camera points Xc [..., 3] are the model's own per-view points
(VGGT: depth unprojected with its K; pi3: local_points).

The self-check of a correspondence (frame i pixel p -> measured position q in frame j) against the model geometry:
  p_hat     = proj(K_j, E_j E_i^-1 Xc_i(p))            model-implied position in j
  s         = d p_hat / d log depth_i(p)               depth sensitivity (px per unit log depth; small = depth not measured)
  r         = q - p_hat                                residual (px)
  dlog_hat  = <r, s> / |s|^2                           log-depth error that would explain r along the epipolar line
  r_perp    = |r - dlog_hat s|                         the part no depth change can explain (camera / match error)
"""
import numpy as np


def to_h(E):
    E = np.asarray(E, np.float64)
    if E.shape[-2] == 4:
        return E
    out = np.zeros(E.shape[:-2] + (4, 4)); out[..., :3, :] = E; out[..., 3, 3] = 1
    return out


def cam_to_world(Xc, E):
    R, t = E[:3, :3], E[:3, 3]
    return (Xc - t) @ R


def world_to_cam(Xw, E):
    return Xw @ E[:3, :3].T + E[:3, 3]


def project(Xc, K):
    """Xc [..., 3] -> pixels [..., 2], z [...]."""
    z = Xc[..., 2]
    uv = Xc @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        p = uv[..., :2] / uv[..., 2:3]
    return p, z


def unproject(depth, K):
    """depth [H, W] -> camera points [H, W, 3] (pixel centres at integer coordinates)."""
    H, W = depth.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    Ki = np.linalg.inv(K)
    rays = np.stack([xs, ys, np.ones_like(xs)], -1) @ Ki.T
    return rays * depth[..., None]


def implied_pos(Xc_i, E_i, E_j, K_j, eps=0.01):
    """Model-implied position in frame j and its depth sensitivity. Returns p_hat [..., 2], s [..., 2], z_j [...]."""
    Xw = cam_to_world(Xc_i, E_i)
    p, z = project(world_to_cam(Xw, E_j), K_j)
    pe, _ = project(world_to_cam(cam_to_world(Xc_i * np.exp(eps), E_i), E_j), K_j)
    return p, (pe - p) / eps, z


def self_check(q, p_hat, s, s_min=1e-6):
    """Residual decomposition for measured positions q. Returns |r|, dlog_hat, r_perp, |s|."""
    r = q - p_hat
    s2 = (s ** 2).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dl = (r * s).sum(-1) / np.maximum(s2, s_min)
    rp = np.linalg.norm(r - dl[..., None] * s, axis=-1)
    return np.linalg.norm(r, axis=-1), dl, rp, np.sqrt(s2)


def fit_intrinsics(Xc, valid=None):
    """Least-squares pinhole (f shared by x and y, free principal point) that projects camera points Xc [H, W, 3] onto
    their own pixel grid (pi3 gives local points, not K). Returns K [3, 3]."""
    H, W = Xc.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    z = Xc[..., 2]
    m = (z > 1e-6) if valid is None else (valid & (z > 1e-6))
    a, b = Xc[..., 0][m] / z[m], Xc[..., 1][m] / z[m]
    # [u; v] = f [a; b] + [cx; cy]
    n = len(a)
    A = np.zeros((2 * n, 3)); A[:n, 0] = a; A[n:, 0] = b; A[:n, 1] = 1; A[n:, 2] = 1
    y = np.r_[xs[m], ys[m]]
    f, cx, cy = np.linalg.lstsq(A, y, rcond=None)[0]
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


def rel_pose(Ea, Eb):
    """Relative pose b <- a: T_b T_a^-1 (4x4)."""
    return to_h(Eb) @ np.linalg.inv(to_h(Ea))


def rot_angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def pair_index(S):
    """Pair order of eval_nonreg.rel_pose_errors (torch.combinations)."""
    return [(i, j) for i in range(S) for j in range(i + 1, S)]


def rel_pose_errors_np(pred_w2c, gt_w2c):
    """Numpy re-implementation of eval_nonreg.rel_pose_errors (pairs i < j; rotation angle; sign-free translation
    direction angle). The relative pose is g[i] g[j]^-1 as in test_co3d.py."""
    P, G = to_h(pred_w2c), to_h(gt_w2c)
    re, te = [], []
    for i, j in pair_index(len(P)):
        rp = P[i] @ np.linalg.inv(P[j]); rg = G[i] @ np.linalg.inv(G[j])
        re.append(rot_angle(rp[:3, :3].T @ rg[:3, :3]))
        a, b = rp[:3, 3], rg[:3, 3]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-15 or nb < 1e-15:
            te.append(90.0 if na < 1e-15 or nb < 1e-15 else 0.0); continue
        c = abs(np.dot(a, b) / (na * nb))
        te.append(float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
    return np.array(re), np.array(te)


def auc(r_err, t_err, T):
    m = np.maximum(r_err, t_err)
    hist, _ = np.histogram(m, bins=np.arange(T + 1))
    return float(np.mean(np.cumsum(hist / max(len(m), 1))))


def sampson(p, q, F):
    """Sampson distance (px) of matches p -> q [N, 2] under F (q^T F p = 0)."""
    ph = np.c_[p, np.ones(len(p))]; qh = np.c_[q, np.ones(len(q))]
    Fp = ph @ F.T; Ftq = qh @ F
    num = (qh * Fp).sum(1) ** 2
    den = Fp[:, 0] ** 2 + Fp[:, 1] ** 2 + Ftq[:, 0] ** 2 + Ftq[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def fundamental(E_i, E_j, K_i, K_j):
    T = rel_pose(E_i, E_j)
    R, t = T[:3, :3], T[:3, 3]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    return np.linalg.inv(K_j).T @ tx @ R @ np.linalg.inv(K_i)


def umeyama_sim3(X, Y):
    """Similarity (c, R, t) minimising |c R X + t - Y| for [N, 3] point sets."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    C = Yc.T @ Xc / len(X)
    U, D, Vt = np.linalg.svd(C)
    Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        Sg[2, 2] = -1
    R = U @ Sg @ Vt
    c = np.trace(np.diag(D) @ Sg) / max((Xc ** 2).sum() / len(X), 1e-15)
    return c, R, my - c * R @ mx


def pair_parallax(depth_i, K_i, E_i, E_j, depth_j=None, K_j=None, occ_tol=0.05, step=4):
    """GT pair statistics from frame i's GT depth: median triangulation angle (deg) at points visible in j, and the
    share of frame-i points that land inside frame j (overlap; occlusion-checked when depth_j is given)."""
    D = depth_i[::step, ::step]
    H, W = depth_i.shape
    ys, xs = np.mgrid[0:H:step, 0:W:step].astype(np.float64)
    v = D > 0
    if v.sum() < 10:
        return np.nan, np.nan
    rays = np.stack([xs[v], ys[v], np.ones(v.sum())], -1) @ np.linalg.inv(K_i).T
    Xc = rays * D[v][:, None]
    Xw = cam_to_world(Xc, E_i)
    Kj = K_i if K_j is None else K_j
    pj, zj = project(world_to_cam(Xw, E_j), Kj)
    ins = (zj > 1e-6) & (pj[:, 0] >= 0) & (pj[:, 0] <= W - 1) & (pj[:, 1] >= 0) & (pj[:, 1] <= H - 1)
    if depth_j is not None and ins.any():
        dj = depth_j[np.round(pj[ins, 1]).astype(int), np.round(pj[ins, 0]).astype(int)]
        ok = (dj <= 0) | (np.abs(dj - zj[ins]) < occ_tol * zj[ins])
        ins[np.nonzero(ins)[0][~ok]] = False
    if ins.sum() < 10:
        return np.nan, float(ins.mean())
    ci = -E_i[:3, :3].T @ E_i[:3, 3]; cj = -E_j[:3, :3].T @ E_j[:3, 3]
    a, b = Xw[ins] - ci, Xw[ins] - cj
    cosang = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return float(np.degrees(np.median(np.arccos(np.clip(cosang, -1, 1))))), float(ins.mean())
