"""Measure-and-correct (MC): test-time, training-free fusion of a 3D foundation model's depth with the parallax
that the images actually show.

For every sequence the model has already been run on (run_models.py output), the frame-0 depth is re-estimated
per pixel as a MAP estimate over log-depth:

    E(p, d) = (log d - log D0(p))^2 / (2 sigma_p(p)^2)  +  sum_k m_k(p) * rho(|u_k(d) - q_k(p)| / sigma_f)

  * prior term: the model's own depth D0, with a precision that grows with the model's own confidence
    (sigma_p = sigma0 * (c_ref / conf)^gamma). Low confidence = the model has noticed a conflict = weak prior.
  * evidence term: q_k(p) = p + flow_0k(p) from RAFT (forward-backward consistent pixels only), u_k(d) = the
    projection into frame k of the frame-0 ray point at depth d, with the relative pose (R_k, t_k) estimated
    from the flow alone (homography vs essential matrix, off-plane fraction model selection; the homography
    is decomposed, so a pure rotation gives t = 0 and therefore no depth evidence at all).
  * rho: truncated quadratic (flow outliers cap at rho_max).

The translation scale of each pair is aligned to the model depth (median over pixels with enough parallax),
because two views fix depth only up to scale. With no measurable parallax (pure rotation, s = 0) the evidence
term is flat in d and the output equals the model depth. Frames k > 0 and all other fields are copied unchanged.
"""
import argparse, glob, os, time
import numpy as np
import torch
import torch.nn.functional as F
import cv2


def load_frames(seq_dir, res, hw=None):
    """Frames resized to res x res, or to hw = (h, w) when given (the model's non-square output grid)."""
    h, w = hw if hw is not None else (res, res)
    ims = []
    for f in sorted(glob.glob(os.path.join(seq_dir, "[0-9][0-9].png"))):
        im = cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if im.shape[0] != h or im.shape[1] != w:
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        ims.append(im)
    return ims


class Flow:
    """RAFT-large (torchvision), forward + backward flow and a forward-backward consistency mask."""
    def __init__(self, device):
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        self.net = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()
        self.device = device

    def _prep(self, im):
        t = torch.from_numpy(im).float().permute(2, 0, 1)[None].to(self.device) / 127.5 - 1.0
        h, w = t.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        return F.pad(t, (0, pw, 0, ph), mode="replicate"), h, w

    @torch.no_grad()
    def __call__(self, a, b):
        ta, h, w = self._prep(a); tb, _, _ = self._prep(b)
        fw = self.net(ta, tb)[-1][..., :h, :w]
        bw = self.net(tb, ta)[-1][..., :h, :w]
        ys, xs = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device), indexing="ij")
        gx = (xs + fw[0, 0]) / (w - 1) * 2 - 1; gy = (ys + fw[0, 1]) / (h - 1) * 2 - 1
        bw_at = F.grid_sample(bw, torch.stack([gx, gy], -1)[None], align_corners=True)[0]
        err = (fw[0] + bw_at).norm(dim=0)
        inside = (gx.abs() <= 1) & (gy.abs() <= 1)
        ok = inside & (err < 1.0 + 0.05 * fw[0].norm(dim=0))
        return fw[0].permute(1, 2, 0), ok          # [h,w,2] (dx, dy), [h,w] bool


def off_plane_fraction(p0, p1, K):
    """Classical model selection on correspondences (same statistic family as classical_stats.py):
    share of essential-matrix inliers with homography transfer error > 1 px. Also returns the median
    homography transfer error over all correspondences (the flow noise floor for the rotation test)."""
    H, mh = cv2.findHomography(p0, p1, cv2.RANSAC, 1.5)
    E, me = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.5)
    h_err, noise = np.nan, 0.5
    if H is not None:
        eh = np.linalg.norm(cv2.perspectiveTransform(p0[:, None].astype(np.float64), H)[:, 0] - p1, axis=1)
        h_err = float(np.median(eh))
        if mh is not None and mh.sum() >= 20:
            noise = float(np.median(eh[mh.ravel().astype(bool)]))     # flow noise floor on H-consistent points
    if H is None or E is None or me is None:
        return np.nan, H, E, me, h_err
    E = E[:3]
    inl = me.ravel().astype(bool)
    if inl.sum() < 20:
        return np.nan, H, E, me, h_err
    ph = cv2.perspectiveTransform(p0[inl][:, None].astype(np.float64), H)[:, 0]
    thr = max(1.0, 3.0 * noise)        # flow errors grow with the displacement: an adaptive off-plane threshold
    return float(np.mean(np.linalg.norm(ph - p1[inl], axis=1) > thr)), H, E, me, h_err


def rotation_fit(p0, p1, K):
    """Best pure rotation between the two views (orthogonal Procrustes on calibrated rays) and its median
    reprojection error in px. A pure rotation maps every pixel by K R K^-1 whatever the depth."""
    Kinv = np.linalg.inv(K)
    r0 = (Kinv @ np.c_[p0, np.ones(len(p0))].T).T; r0 /= np.linalg.norm(r0, axis=1, keepdims=True)
    r1 = (Kinv @ np.c_[p1, np.ones(len(p1))].T).T; r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
    U, _, Vt = np.linalg.svd(r1.T @ r0)
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    q = (K @ (R @ r0.T)).T
    q = q[:, :2] / q[:, 2:3]
    return R, float(np.median(np.linalg.norm(q - p1, axis=1)))


def depth_plane(D0, K, stride=8):
    """The model's frame-0 points (central 80%, subsampled) and their rays, used to resolve the homography
    decomposition's two-fold ambiguity and to set the plane distance (the scale of t/d)."""
    h, w = D0.shape
    ys, xs = np.mgrid[int(0.1 * h):int(0.9 * h):stride, int(0.1 * w):int(0.9 * w):stride]
    z = D0[ys, xs].astype(np.float64).ravel()
    ray = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs, dtype=np.float64)], -1).reshape(-1, 3)
    return ray, z


def plane_fit_to_model(n, ray, z):
    """For a candidate plane normal n: the plane distance d that puts the plane through the model's points
    (median of n.X) and the misfit (median |log(z_plane / z_model)|) of that plane to the model depth."""
    X = ray * z[:, None]
    d = float(np.median(X @ n))
    denom = ray @ n
    ok = (denom > 1e-6) & (d > 0)
    if ok.mean() < 0.5:
        return d, np.inf
    zp = d / denom[ok]
    return d, float(np.median(np.abs(np.log(zp / z[ok]))))


def relative_pose(p0, p1, K, tau_plane, R_model, rot_tol_px, plane_D0=None):
    """Relative pose frame0 -> frame k from correspondences only.
    1. Pure-rotation check: if a single rotation explains the flow to within rot_tol_px (median), the views
       carry no depth evidence: return (R, t = 0).
    2. Planar flow (off-plane fraction below tau_plane): decompose the homography and keep the solution whose
       rotation is closest to the model's; t is t/d for the dominant plane.
    3. Otherwise: essential matrix + cheirality (unit t).
    Returns R, t, the off-plane fraction and the rotation-fit error."""
    Rr, rot_err = rotation_fit(p0, p1, K)
    opf, H, E, me, h_err = off_plane_fraction(p0, p1, K)
    # a rotation is accepted when it explains the flow about as well as the best homography (flow noise floor)
    if rot_err < max(rot_tol_px, 1.25 * (h_err if np.isfinite(h_err) else 0.0) + 0.25):
        return Rr, np.zeros(3), opf, rot_err, "rotation"
    if H is None:
        return None, None, opf, rot_err, "none"
    if np.isnan(opf) or opf < tau_plane:
        n, Rs, ts, ns = cv2.decomposeHomographyMat(H, K)
        best, bd = None, np.inf
        for R, t, nn in zip(Rs, ts, ns):
            if nn[2, 0] <= 0:         # plane n.X = d > 0 in front of the camera needs n_z > 0
                continue
            if plane_D0 is not None:  # the plane that sits best in the model's depth (smallest log misfit)
                d, score = plane_fit_to_model(nn[:, 0], *plane_D0)
            else:
                d, score = 1.0, np.degrees(np.arccos(np.clip((np.trace(R @ R_model.T) - 1) / 2, -1, 1)))
            if score < bd:
                best, bd = (R, t[:, 0], d), score
        if best is None:
            return Rs[0], ts[0][:, 0], opf, rot_err, "plane_unscaled"
        R, t, d = best
        if plane_D0 is not None:      # t is t/d: put it on the model's depth scale with that plane's distance
            return R, t * d, opf, rot_err, "plane"
        return R, t, opf, rot_err, "plane_unscaled"
    _, R, t, _ = cv2.recoverPose(E, p0, p1, K, mask=me.copy())
    return R, t[:, 0], opf, rot_err, "essential"


_SIFT = None


def sift_matches(a, b, ratio=0.75):
    """SIFT + ratio test + mutual check between two RGB frames (the classical test's matcher). Precise
    correspondences for the relative pose; RAFT flow is only used as dense evidence."""
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=4000)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    ka, da = _SIFT.detectAndCompute(ga, None); kb, db = _SIFT.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m_ab = bf.knnMatch(da, db, k=2); m_ba = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(db, da, k=1) if m}
    good = [m[0] for m in m_ab if len(m) == 2 and m[0].distance < ratio * m[1].distance and m_ba.get(m[0].trainIdx) == m[0].queryIdx]
    if len(good) < 30:
        return None, None
    p0 = np.float64([ka[m.queryIdx].pt for m in good]); p1 = np.float64([kb[m.trainIdx].pt for m in good])
    return p0, p1


def pose_error(R, t, R_gt, t_gt):
    """Rotation error (deg) and translation-direction error (deg) against GT (diagnostic only)."""
    er = np.degrees(np.arccos(np.clip((np.trace(R @ R_gt.T) - 1) / 2, -1, 1)))
    if np.linalg.norm(t) < 1e-12 or np.linalg.norm(t_gt) < 1e-12:
        return float(er), np.nan
    et = np.degrees(np.arccos(np.clip(t @ t_gt / np.linalg.norm(t) / np.linalg.norm(t_gt), -1, 1)))
    return float(er), float(et)


def quat_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@torch.no_grad()
def refine_frame0(D0, conf, flows, poses, K, a, device):
    """MAP over a log-depth grid around the model depth. flows: list of (flow [h,w,2], ok [h,w]);
    poses: list of (R, t) mapping frame-0 camera coordinates to frame k (x_k = R x_0 + t)."""
    h, w = D0.shape
    D0t = torch.from_numpy(D0).to(device).clamp_min(1e-6)
    ct = torch.from_numpy(conf).to(device).clamp_min(1e-6)
    sig_p = a.sigma0 * (a.c_ref / ct) ** a.gamma                       # prior std in log-depth
    deltas = torch.linspace(-a.span, a.span, a.n_bins, device=device)  # [B]
    logd = torch.log(D0t)[None] + deltas[:, None, None]                 # [B,h,w]
    E = deltas[:, None, None] ** 2 / (2 * sig_p[None] ** 2)
    Kt = torch.from_numpy(K).float().to(device)
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    ray = torch.stack([(xs - Kt[0, 2]) / Kt[0, 0], (ys - Kt[1, 2]) / Kt[1, 1], torch.ones_like(xs)], -1)  # [h,w,3]
    n_ev = torch.zeros(h, w, device=device)
    for (fl, ok), (R, t) in zip(flows, poses):
        if R is None:
            continue
        Rt = torch.from_numpy(R).float().to(device); tt = torch.from_numpy(t).float().to(device)
        q = torch.stack([xs + fl[..., 0], ys + fl[..., 1]], -1)            # [h,w,2]
        X = torch.exp(logd)[..., None] * ray[None]                          # [B,h,w,3]
        Xk = X @ Rt.T + tt                                                  # [B,h,w,3]
        z = Xk[..., 2].clamp_min(1e-6)
        u = torch.stack([Kt[0, 0] * Xk[..., 0] / z + Kt[0, 2], Kt[1, 1] * Xk[..., 1] / z + Kt[1, 2]], -1)
        r2 = ((u - q[None]) ** 2).sum(-1) / a.sigma_f ** 2
        valid = ok[None] & (Xk[..., 2] > 1e-6)
        E = E + torch.where(valid, 0.5 * r2.clamp_max(a.rho_max), torch.zeros_like(r2))
        n_ev += ok.float()
    j = E.argmin(0)                                                         # [h,w]
    # parabolic refinement of the argmin
    jm, jp = (j - 1).clamp_min(0), (j + 1).clamp_max(a.n_bins - 1)
    e0 = E.gather(0, j[None])[0]; em = E.gather(0, jm[None])[0]; ep = E.gather(0, jp[None])[0]
    den = em - 2 * e0 + ep
    off = torch.where((den > 1e-9) & (jm != j) & (jp != j), 0.5 * (em - ep) / den, torch.zeros_like(den))
    step = deltas[1] - deltas[0]
    d_best = deltas[j] + off.clamp(-0.5, 0.5) * step
    out = D0t * torch.exp(d_best)
    return out.cpu().numpy().astype(np.float32), d_best.cpu().numpy(), n_ev.cpu().numpy()


@torch.no_grad()
def refine_frame0_sweep(D0, conf, flows, poses, K, a, device):
    """Plane-sweep version: absolute inverse-depth hypotheses shared by all pixels, so the flow evidence can be
    aggregated over a window (box filter, size a.win) before the per-pixel MAP; pixels without valid flow get
    their neighbours' evidence, and a print's evidence for one plane adds up coherently.
    E(p, j) = (log(1/rho_j) - log D0(p))^2 / (2 sigma_p(p)^2) + box_win( sum_k rho(|u_k(1/rho_j) - q_k| / sigma_f) )"""
    h, w = D0.shape
    D0t = torch.from_numpy(D0).to(device).clamp_min(1e-6)
    ct = torch.from_numpy(conf).to(device).clamp_min(1e-6)
    sig_p = a.sigma0 * (a.c_ref / ct) ** a.gamma
    lo, hi = torch.quantile(D0t.flatten()[::7], torch.tensor([0.01, 0.99], device=device))
    rho = torch.linspace(float(1 / (hi * a.sweep_far)), float(1 / (lo / a.sweep_near)), a.n_bins, device=device)  # [B]
    logd = -torch.log(rho)[:, None, None]                                    # [B,1,1]
    Kt = torch.from_numpy(K).float().to(device)
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    ray = torch.stack([(xs - Kt[0, 2]) / Kt[0, 0], (ys - Kt[1, 2]) / Kt[1, 1], torch.ones_like(xs)], -1)
    ev = torch.zeros(a.n_bins, h, w, device=device)
    n_ev = torch.zeros(h, w, device=device)
    for (fl, ok), (R, t) in zip(flows, poses):
        if R is None or np.linalg.norm(t) == 0:
            continue
        Rt = torch.from_numpy(R).float().to(device); tt = torch.from_numpy(t).float().to(device)
        q = torch.stack([xs + fl[..., 0], ys + fl[..., 1]], -1)
        for j0 in range(0, a.n_bins, 32):                                    # chunk the bins to bound memory
            r_ = rho[j0:j0 + 32]
            X = ray[None] / r_[:, None, None, None]                         # [b,h,w,3]
            Xk = X @ Rt.T + tt
            z = Xk[..., 2].clamp_min(1e-6)
            u = torch.stack([Kt[0, 0] * Xk[..., 0] / z + Kt[0, 2], Kt[1, 1] * Xk[..., 1] / z + Kt[1, 2]], -1)
            r2 = ((u - q[None]) ** 2).sum(-1) / a.sigma_f ** 2
            valid = ok[None] & (Xk[..., 2] > 1e-6)
            ev[j0:j0 + 32] += torch.where(valid, 0.5 * r2.clamp_max(a.rho_max), torch.zeros_like(r2))
        n_ev += ok.float()
    if a.win > 1:
        ev = F.avg_pool2d(ev[None], a.win, stride=1, padding=a.win // 2, count_include_pad=False)[0]
    E = (logd - torch.log(D0t)[None]) ** 2 / (2 * sig_p[None] ** 2) + ev
    j = E.argmin(0)
    jm, jp = (j - 1).clamp_min(0), (j + 1).clamp_max(a.n_bins - 1)
    e0 = E.gather(0, j[None])[0]; em = E.gather(0, jm[None])[0]; ep = E.gather(0, jp[None])[0]
    den = em - 2 * e0 + ep
    off = torch.where((den > 1e-9) & (jm != j) & (jp != j), 0.5 * (em - ep) / den, torch.zeros_like(den))
    r_best = rho[j] + off.clamp(-0.5, 0.5) * (rho[1] - rho[0])
    out = 1 / r_best.clamp_min(1e-9)
    if float(n_ev.sum()) == 0 or not any(p[0] is not None and np.linalg.norm(p[1]) > 0 for p in poses):
        out = D0t                                                          # no translation evidence at all
    d_best = torch.log(out) - torch.log(D0t)
    return out.cpu().numpy().astype(np.float32), d_best.cpu().numpy(), n_ev.cpu().numpy()


def align_scale(D0, flow_ok, fl, R, t, K, min_angle_deg):
    """Two-view depth up to scale: triangulate (midpoint) on pixels whose triangulation angle is large enough
    (a pure rotation has none), and scale t so the median triangulated depth equals the model's median there."""
    h, w = D0.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    sel = flow_ok & (np.random.default_rng(0).random((h, w)) < 0.05)
    if sel.sum() < 200 or np.linalg.norm(t) < 1e-9:
        return None
    Kinv = np.linalg.inv(K)
    p0 = np.stack([xs[sel], ys[sel], np.ones(sel.sum())], 0)
    p1 = np.stack([xs[sel] + fl[..., 0][sel], ys[sel] + fl[..., 1][sel], np.ones(sel.sum())], 0)
    r0 = Kinv @ p0; r1 = R.T @ (Kinv @ p1)                 # both rays in frame-0 coordinates
    c1 = -R.T @ t                                           # camera-k centre in frame 0
    # midpoint triangulation: minimise |a r0 - (c1 + b r1)|
    A11 = (r0 * r0).sum(0); A12 = -(r0 * r1).sum(0); A22 = (r1 * r1).sum(0)
    b1 = (r0 * c1[:, None]).sum(0); b2 = -(r1 * c1[:, None]).sum(0)
    det = A11 * A22 - A12 ** 2
    good = det > 1e-12
    a_ = (b1 * A22 - A12 * b2) / np.where(good, det, 1)
    z_tri = a_ * r0[2]
    cosang = (r0 * r1).sum(0) / (np.linalg.norm(r0, axis=0) * np.linalg.norm(r1, axis=0))
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    keep = good & (z_tri > 0) & (ang > min_angle_deg)
    if keep.sum() < 100:
        return None
    return float(np.median(D0[sel][keep]) / np.median(z_tri[keep]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True)
    ap.add_argument("--in_root", required=True, help="run_models output root (contains <model>/)")
    ap.add_argument("--model", default="vggt")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--out_model", default=None, help="default <model>_mc")
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--sigma0", type=float, default=0.3, help="prior std in log-depth at conf = c_ref")
    ap.add_argument("--c_ref", type=float, default=None, help="reference confidence (default: per-image median)")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--sigma_f", type=float, default=1.0, help="flow noise (px)")
    ap.add_argument("--rho_max", type=float, default=9.0)
    ap.add_argument("--span", type=float, default=1.5)
    ap.add_argument("--n_bins", type=int, default=192)
    ap.add_argument("--tau_plane", type=float, default=0.1259, help="off-plane fraction threshold (D5-A winner tau)")
    ap.add_argument("--min_angle_deg", type=float, default=0.2, help="triangulation angle needed for scale alignment")
    ap.add_argument("--rot_tol_px", type=float, default=1.0, help="median px error under which a pure rotation explains the flow")
    ap.add_argument("--n_corr", type=int, default=4000)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--mode", choices=["pixel", "sweep"], default="sweep")
    ap.add_argument("--win", type=int, default=15, help="sweep: evidence aggregation window (px, odd)")
    ap.add_argument("--sweep_near", type=float, default=4.0, help="sweep: nearest hypothesis = D0 1st pct / this")
    ap.add_argument("--sweep_far", type=float, default=4.0, help="sweep: farthest hypothesis = D0 99th pct * this")
    ap.add_argument("--save_debug", action="store_true")
    ap.add_argument("--corr", choices=["sift", "flow"], default="sift", help="correspondences for the relative pose")
    ap.add_argument("--K_source", choices=["model", "meta"], default="model",
                    help="model: focal from the model's rays; meta: calibrated intrinsics from meta.json")
    ap.add_argument("--pose_source", choices=["flow", "model", "gt"], default="flow",
                    help="flow: relative pose from the flow (H / E); model: the model's predicted relative pose")
    a = ap.parse_args()
    device = "cuda"
    out_model = a.out_model or f"{a.model}_mc"
    out_dir = os.path.join(a.out_root, out_model); os.makedirs(out_dir, exist_ok=True)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][a.shard::a.n_shards]
    flow = Flow(device)
    rng = np.random.default_rng(0)
    print(f"[refine_mc] n_seq={len(seqs)} gpu={torch.cuda.get_device_name(0)} args={vars(a)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        src = os.path.join(a.in_root, a.model, key + ".npz"); of = os.path.join(out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        if not os.path.exists(src):
            print("MISSING", src, flush=True); continue
        z = dict(np.load(src, allow_pickle=True))
        ims = load_frames(sd, a.res)
        D0 = z["depth_z"][0].astype(np.float32); conf0 = z["conf"][0].astype(np.float32)
        f = float(z["focal_px"][0]) * a.res / float(z["res"]) if "res" in z else float(z["focal_px"][0])
        K = np.array([[f, 0, (a.res - 1) / 2], [0, f, (a.res - 1) / 2], [0, 0, 1]], dtype=np.float64)
        if a.K_source == "meta":
            # calibrated-camera setting (EXIF / calibration): intrinsics from the stimulus metadata
            import json
            Km = np.array(json.load(open(os.path.join(sd, "meta.json")))["K"], dtype=np.float64)
            sc = a.res / (2 * Km[0, 2] + 1) if abs(2 * Km[0, 2] + 1 - a.res) > 2 else 1.0
            K = np.array([[Km[0, 0] * sc, 0, (a.res - 1) / 2], [0, Km[1, 1] * sc, (a.res - 1) / 2], [0, 0, 1]])
        Rm = [quat_to_R(q) for q in z["cam_quats"].astype(np.float64)]
        t0 = time.time()
        plane0 = depth_plane(D0, K)
        flows, poses, info, pose_err = [], [], [], []
        gt_cams = None
        if os.path.exists(os.path.join(sd, "meta.json")):
            import json, ast
            _m = json.load(open(os.path.join(sd, "meta.json")))
            if "cams" in _m:
                gt_cams = _m["cams"] if isinstance(_m["cams"], list) else ast.literal_eval(_m["cams"])
        for k in range(1, len(ims)):
            fl, ok = flow(ims[0], ims[k])
            fl_np, ok_np = fl.cpu().numpy(), ok.cpu().numpy()
            ys, xs = np.nonzero(ok_np)
            if len(xs) < 200:
                flows.append((fl, ok)); poses.append((None, None)); info.append((k, np.nan, None, np.nan, None)); continue
            p0 = p1 = None
            if a.corr == "sift":
                p0, p1 = sift_matches(ims[0], ims[k])
            if p0 is None:                                   # flow correspondences (or too few SIFT matches)
                sel = rng.choice(len(xs), min(a.n_corr, len(xs)), replace=False)
                p0 = np.stack([xs[sel], ys[sel]], 1).astype(np.float64)
                p1 = p0 + fl_np[ys[sel], xs[sel]].astype(np.float64)
            R_model = (Rm[k].T @ Rm[0])                     # cam2world: x_k = R_k^T R_0 x_0 + R_k^T (t_0 - t_k)
            t_model = Rm[k].T @ (z["cam_trans"][0].astype(np.float64) - z["cam_trans"][k].astype(np.float64))
            R, t, opf, rot_err, kind = relative_pose(p0, p1, K, a.tau_plane, R_model, a.rot_tol_px, plane0)
            if a.pose_source == "model" and kind != "rotation":
                # the model's own relative pose (same units as its depth); the flow only decides whether there
                # is translation evidence at all (pure-rotation check above)
                R, t, kind = R_model, t_model, "model"
            if a.pose_source == "gt" and kind != "rotation":
                # ORACLE diagnostic only: GT relative pose from meta.json (OpenCV world->camera, frame 0 = identity),
                # translation put on the model's depth scale through z_med
                import json, ast
                mt = json.load(open(os.path.join(sd, "meta.json")))
                cams = mt["cams"] if isinstance(mt["cams"], list) else ast.literal_eval(mt["cams"])
                R = np.array(cams[k]["R_cw"], dtype=np.float64)
                t = np.array(cams[k]["t_cw"], dtype=np.float64) * float(np.median(D0)) / float(mt["z_med"])
                kind = "model"
            s = None
            if R is not None and np.linalg.norm(t) > 0 and kind in ("essential", "plane_unscaled"):
                s = align_scale(D0, ok_np, fl_np, R, t, K, a.min_angle_deg)
                t = t * s if s is not None else np.zeros(3)
            elif kind in ("plane", "model"):
                s = 1.0
            flows.append((fl, ok)); poses.append((R, t))
            info.append((k, opf, None if t is None else float(np.linalg.norm(t)), rot_err, s))
            if gt_cams is not None and R is not None:        # diagnostic only: pose error against GT
                er, et = pose_error(R, t, np.array(gt_cams[k]["R_cw"]), np.array(gt_cams[k]["t_cw"]))
                pose_err.append((k, er, et, {"rotation": 0, "plane": 1, "plane_unscaled": 1, "essential": 2, "model": 3}.get(kind, -1)))
        c_ref = a.c_ref if a.c_ref is not None else float(np.median(conf0))
        a_eff = argparse.Namespace(**{**vars(a), "c_ref": c_ref})
        fn = refine_frame0_sweep if a.mode == "sweep" else refine_frame0
        D0n, dlog, n_ev = fn(D0, conf0, flows, poses, K, a_eff, device)
        if a.save_debug:
            z["mc_dlog"] = dlog.astype(np.float16); z["mc_n_ev"] = n_ev.astype(np.uint8)
        z["depth_z"] = z["depth_z"].copy(); z["depth_z"][0] = D0n
        z["mc_dlog_median_abs"] = np.float32(np.median(np.abs(dlog)))
        nz = lambda v: np.nan if v is None else v
        z["mc_info"] = np.array([[k, nz(o), nz(tn), nz(re), nz(sc)] for k, o, tn, re, sc in info], dtype=np.float32)  # k, off-plane, |t|, rot err px, scale
        z["mc_runtime_s"] = np.float32(time.time() - t0)
        if pose_err:
            z["mc_pose_err"] = np.array(pose_err, dtype=np.float32)   # k, rot err deg, t-dir err deg, kind code
        np.savez_compressed(of, **z)
        if i % a.log_every == 0:
            inf = [(round(float(nz(x[1])), 3), round(float(nz(x[3])), 2), None if x[4] is None else round(float(x[4]), 2)) for x in info]
            print(f"  {i}/{len(seqs)} {key[-60:]} |dlog|med={z['mc_dlog_median_abs']:.3f} (opf, rot_err, scale)={inf} {time.time()-t0:.2f}s", flush=True)
    print("[refine_mc] done", flush=True)


if __name__ == "__main__":
    main()
