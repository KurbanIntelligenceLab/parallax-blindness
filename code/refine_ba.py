"""Relief bundle adjustment (RBA): training-free, test-time arbitration between a 3D foundation model's depth
(the prior) and the parallax the images show, with few unknowns so that the cameras come out precise.

Model of frame-0 inverse depth (a ray-preserving relief family around the model's own layout plane):
    rho(x) = (1 - lam) * (pi(x) + da*u + db*v) + lam * rho0(x)
  rho0 = 1 / model depth; pi = affine least-squares fit of rho0 in normalised coordinates (u, v) (the layout
  plane); lam = 1 is the model, lam = 0 a (slanted) plane, i.e. a print, lam = -1 the relief flipped (hollow).
Unknowns: lam, da, db, a shared focal scale fs, and a 6-DoF camera per frame k = 1..V-1 (x_k = R_k X + t_k).
Observations: textured, forward-backward-consistent RAFT correspondences frame 0 -> k. Robust (Huber) least
squares over all frames, multi-start (lam in {1, 0, -1} x camera inits), with weak priors lam ~ N(1, 0.5^2)
and fs ~ N(1, 0.1^2). The gauge (global scale) is fixed because rho is tied to rho0's scale.
Observability: per frame, the best pure rotation with a free focal; a frame carries depth evidence only if the
joint fit beats it by a margin. No evidence-bearing frame -> output = model depth, bit-identical.
Optional second stage (--refine sweep): the per-pixel plane-sweep MAP of refine_mc.py with the RBA cameras.
"""
import argparse, json, os, time
import numpy as np
import torch
import cv2
from scipy.optimize import least_squares
from refine_mc import Flow, load_frames, refine_frame0_sweep, quat_to_R, pose_error
from refine_ra import textured_sample, rotation_free_focal


def affine_fit(rho0, uu, vv, mask):
    A = np.c_[uu[mask], vv[mask], np.ones(mask.sum())]
    coef, *_ = np.linalg.lstsq(A, rho0[mask], rcond=None)
    return coef    # rho_pi = c0*u + c1*v + c2


def frame0_grid(z, res=None):
    """Frame-0 model depth, focal, principal point c = (cx, cy), normalised coordinates, inverse depth and its layout
    plane, on the depth map's own h x w grid (square or not). focal_px is in model pixels of width z["res_hw"][1] when
    saved, else z["res"] (square models). res is kept for old callers and unused."""
    D0 = z["depth_z"][0].astype(np.float64)
    h, w = D0.shape
    wm = float(z["res_hw"][1]) if "res_hw" in z else float(z["res"])
    f0 = float(z["focal_px"][0]) * w / wm
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    yy, xx = np.mgrid[0:h, 0:w]
    U, V = (xx - c[0]) / f0, (yy - c[1]) / f0
    rho0 = 1.0 / np.maximum(D0, 1e-6)
    cm = np.zeros((h, w), bool); cm[int(.1 * h):int(.9 * h), int(.1 * w):int(.9 * w)] = True
    return D0, f0, c, U, V, rho0, affine_fit(rho0, U, V, cm)


def relief_depth(rho0, U, V, pc, lam, da, db, fs):
    """Depth of the relief family member (lam, slant da/db, focal scale fs) around the model's layout plane pc."""
    rho = (1 - lam) * (pc[0] * U + pc[1] * V + pc[2] + da * U / fs + db * V / fs) + lam * rho0
    return (1.0 / np.maximum(rho, 1e-6)).astype(np.float32)


def unpack(p, nf):
    lam, da, db, lfs = p[:4]
    cams = p[4:].reshape(nf, 6)
    return lam, da, db, lfs, cams


def residuals(p, data, nf, pri):
    lam, da, db, lfs, cams = unpack(p, nf)
    fs = np.exp(lfs)
    out = []
    for k in range(nf):
        u, v, rho0p, pip, q, f0, c = data[k]
        f = f0 * fs
        uu, vv = u * f0 / f, v * f0 / f                 # normalised coordinates under the scaled focal
        rho = (1 - lam) * (pip + da * uu + db * vv) + lam * rho0p
        rho = np.maximum(rho, 1e-6)
        X = np.stack([uu / rho, vv / rho, 1 / rho], 1)
        R, _ = cv2.Rodrigues(cams[k, :3].reshape(3, 1))
        Xk = X @ R.T + cams[k, 3:]
        z = np.maximum(Xk[:, 2], 1e-6)
        out.append((f * Xk[:, 0] / z + c[0] - q[:, 0]))
        out.append((f * Xk[:, 1] / z + c[1] - q[:, 1]))
    out.append(np.array([(lam - 1.0) / pri["lam_sd"] * pri["w"], lfs / pri["fs_sd"] * pri["w"]]))
    return np.concatenate(out)


def residuals_regions(p, data, rids, nf, K, pri):
    """Residuals of the region-gain relief family: lam varies over K regions of frame 0 (a grid), while the slanted
    layout plane, the focal scale and the cameras are shared. p = [lam_1..lam_K, da, db, log fs, 6*nf cams]."""
    lamv = p[:K]; da, db, lfs = p[K:K + 3]; cams = p[K + 3:].reshape(nf, 6)
    fs = np.exp(lfs)
    out = []
    for k in range(nf):
        u, v, rho0p, pip, q, f0, c = data[k]
        lam = lamv[rids[k]]
        f = f0 * fs
        uu, vv = u * f0 / f, v * f0 / f
        rho = np.maximum((1 - lam) * (pip + da * uu + db * vv) + lam * rho0p, 1e-6)
        X = np.stack([uu / rho, vv / rho, 1 / rho], 1)
        R, _ = cv2.Rodrigues(cams[k, :3].reshape(3, 1))
        Xk = X @ R.T + cams[k, 3:]
        zk = np.maximum(Xk[:, 2], 1e-6)
        out.append(f * Xk[:, 0] / zk + c[0] - q[:, 0]); out.append(f * Xk[:, 1] / zk + c[1] - q[:, 1])
    out.append(np.array([lfs / pri["fs_sd"] * pri["w"]]))
    return np.concatenate(out)


def solve(data, nf, x0, pri, max_nfev=200, lam_fix=None):
    lo = np.r_[-2.0, -np.inf, -np.inf, np.log(0.8), -np.inf * np.ones(6 * nf)]
    hi = np.r_[3.0, np.inf, np.inf, np.log(1.25), np.inf * np.ones(6 * nf)]
    if lam_fix is not None:                                       # a fixed relief hypothesis: lam pinned, the rest free
        lo[0], hi[0] = lam_fix - 1e-7, lam_fix + 1e-7
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    r = least_squares(residuals, x0, args=(data, nf, pri), loss="huber", f_scale=1.0, method="trf",
                      max_nfev=max_nfev, x_scale="jac", bounds=(lo, hi))
    return r


def per_frame_err(p, data, nf):
    res = residuals(p, data, nf, {"lam_sd": 1, "fs_sd": 1, "w": 0})[:-2]
    errs, i = [], 0
    for k in range(nf):
        n = len(data[k][4])
        e = np.hypot(res[i:i + n], res[i + n:i + 2 * n]); i += 2 * n
        errs.append(float(np.median(e)))
    return errs


def data_cost(p, data, nf):
    """Robust data cost of a fit (least_squares' Huber loss, f_scale 1 px) without the priors, and its residuals."""
    r = residuals(p, data, nf, {"lam_sd": 1, "fs_sd": 1, "w": 0})[:-2]
    zz = r * r
    return 0.5 * float(np.sum(np.where(zz <= 1, zz, 2 * np.sqrt(zz) - 1))), r


def classical_stats(p0, p1, f0, c, thr=1.5):
    """Classical two-view model selection on the same flow correspondences (frame 0 -> k), for the baselines:
    homography and fundamental RANSAC inlier ratios; ORB-SLAM's R_H = S_H / (S_H + S_F) (sigma 1 px; homography
    preferred above 0.45); Torr's GRIC(H) - GRIC(F) per point (< 0 prefers plane or rotation); COLMAP's H/E inlier
    ratio (planar or panoramic above 0.8); and refine_mc's off-plane fraction. NaN when a model cannot be fitted."""
    n = len(p0); out = np.full(6, np.nan)
    if n < 30:
        return out
    K = np.array([[f0, 0, c[0]], [0, f0, c[1]], [0, 0, 1.0]])
    H, mh = cv2.findHomography(p0, p1, cv2.RANSAC, thr)
    F, mf = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, thr, 0.999)
    E, me = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, thr)
    if H is None or F is None or F.shape != (3, 3) or abs(np.linalg.det(H)) < 1e-12:
        return out
    ph, qh = np.c_[p0, np.ones(n)], np.c_[p1, np.ones(n)]
    t = ph @ H.T; e_h1 = np.sum((t[:, :2] / t[:, 2:3] - p1) ** 2, 1)
    t = qh @ np.linalg.inv(H).T; e_h2 = np.sum((t[:, :2] / t[:, 2:3] - p0) ** 2, 1)
    l2 = ph @ F.T; e_f1 = np.sum(l2 * qh, 1) ** 2 / np.maximum(l2[:, 0] ** 2 + l2[:, 1] ** 2, 1e-12)
    l1 = qh @ F; e_f2 = np.sum(l1 * ph, 1) ** 2 / np.maximum(l1[:, 0] ** 2 + l1[:, 1] ** 2, 1e-12)
    sh = np.sum(np.where(e_h1 < 5.991, 5.991 - e_h1, 0) + np.where(e_h2 < 5.991, 5.991 - e_h2, 0))
    sf = np.sum(np.where(e_f1 < 3.841, 5.991 - e_f1, 0) + np.where(e_f2 < 3.841, 5.991 - e_f2, 0))
    eh, ef = (e_h1 + e_h2) / 2, (e_f1 + e_f2) / 2
    sig2 = max(float(np.median(np.minimum(eh, ef))) / 0.4549, 1e-4)        # robust variance from the better model
    gric = lambda e2, d, k: float(np.sum(np.minimum(e2 / sig2, 2.0 * (4 - d)))) + np.log(4) * d * n + np.log(4 * n) * k
    from refine_mc import off_plane_fraction
    opf = off_plane_fraction(p0, p1, K)[0]
    rhe = float(mh.sum()) / max(float(me.sum()), 1.0) if me is not None else np.nan
    return np.array([mh.mean(), mf.mean(), sh / max(sh + sf, 1e-12), (gric(eh, 2, 8) - gric(ef, 3, 7)) / n, rhe, opf])


def lam_se(p, data, nf, hw, grid=6, eps=1e-6):
    """Cluster-robust standard error of lam at the fit p. Flow residuals are correlated over the image, so the iid
    least-squares variance overstates the evidence; the sandwich sums scores over spatial blocks (frame k, cell of a
    grid x grid partition of frame 0), with Huber IRLS weights (f_scale 1 px) and a numerical Jacobian of all unknowns."""
    fr = lambda x: residuals(x, data, nf, {"lam_sd": 1, "fs_sd": 1, "w": 0})[:-2]
    r0 = fr(p)
    J = np.empty((r0.size, p.size))
    for j in range(p.size):
        h = eps * max(1.0, abs(p[j])); pj = p.copy(); pj[j] += h
        J[:, j] = (fr(pj) - r0) / h
    w = np.where(np.abs(r0) <= 1, 1.0, 1.0 / np.maximum(np.abs(r0), 1e-12))
    blocks = []
    for k in range(nf):
        u, v, f0, c = data[k][0], data[k][1], data[k][5], data[k][6]
        cell = (np.clip(((v * f0 + c[1]) / hw[0] * grid).astype(int), 0, grid - 1) * grid
                + np.clip(((u * f0 + c[0]) / hw[1] * grid).astype(int), 0, grid - 1) + k * grid * grid)
        blocks.append(np.r_[cell, cell])                          # x then y residuals of the same points
    blocks = np.concatenate(blocks)
    A = J.T @ (w[:, None] * J)
    g = (w * r0)[:, None] * J
    ub = np.unique(blocks)
    S = np.zeros((p.size, p.size))
    for b in ub:
        sb = g[blocks == b].sum(0); S += np.outer(sb, sb)
    Ai = np.linalg.pinv(A)
    cov = Ai @ S @ Ai * len(ub) / max(len(ub) - 1, 1)
    return float(np.sqrt(max(cov[0, 0], 0.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True)
    ap.add_argument("--in_root", required=True); ap.add_argument("--model", default="vggt")
    ap.add_argument("--out_root", required=True); ap.add_argument("--out_model", default=None)
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--n_corr", type=int, default=1500, help="correspondences per frame for the RBA")
    ap.add_argument("--lam_sd", type=float, default=0.5); ap.add_argument("--fs_sd", type=float, default=0.1)
    ap.add_argument("--rot_margin_px", type=float, default=0.3); ap.add_argument("--rot_abs_px", type=float, default=0.8)
    ap.add_argument("--refine", choices=["none", "sweep"], default="none")
    ap.add_argument("--fit_max_px", type=float, default=1.5, help="abstain when the best fit's median residual exceeds this")
    ap.add_argument("--decision", choices=["select", "continuous"], default="select",
                    help="select: keep the model unless a flat (lam 0) or flipped (lam -1) fit beats it by a likelihood ratio "
                         "above --lr_thresh; continuous: apply the free lam fit (the first RBA version)")
    ap.add_argument("--lr_thresh", type=float, default=50.0); ap.add_argument("--hyp_nfev", type=int, default=100)
    ap.add_argument("--regions", type=int, default=3, help="grid size G of the region-gain fit (G*G gains); <= 1 disables it")
    ap.add_argument("--se_z", type=float, default=None,
                    help="use the correlation-aware rule instead of the LR: switch when lam + se_z * SE(lam) < 0.5")
    ap.add_argument("--c_ref", type=float, default=30.0); ap.add_argument("--sigma0", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--sigma_f", type=float, default=1.0)
    ap.add_argument("--rho_max", type=float, default=9.0); ap.add_argument("--n_bins", type=int, default=192)
    ap.add_argument("--win", type=int, default=15)
    ap.add_argument("--sweep_near", type=float, default=4.0); ap.add_argument("--sweep_far", type=float, default=4.0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true"); ap.add_argument("--log_every", type=int, default=25)
    a = ap.parse_args()
    device = "cuda"
    out_dir = os.path.join(a.out_root, a.out_model or f"{a.model}_rba"); os.makedirs(out_dir, exist_ok=True)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][a.shard::a.n_shards]
    flow = Flow(device); rng = np.random.default_rng(0)
    pri = {"lam_sd": a.lam_sd, "fs_sd": a.fs_sd, "w": 1.0}
    print(f"[refine_ba] n_seq={len(seqs)} gpu={torch.cuda.get_device_name(0)} args={vars(a)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        src = os.path.join(a.in_root, a.model, key + ".npz"); of = os.path.join(out_dir, key + ".npz")
        if (a.skip_existing and os.path.exists(of)) or not os.path.exists(src):
            continue
        z = dict(np.load(src, allow_pickle=True))
        D0, f0, c, U, V, rho0, pc = frame0_grid(z)
        ih, iw = D0.shape; ims = load_frames(sd, a.res, hw=(ih, iw))
        conf0 = z["conf"][0].astype(np.float32)
        K = np.array([[f0, 0, c[0]], [0, f0, c[1]], [0, 0, 1.0]])
        t0 = time.time()
        flows, data, rot, rids, cls = [], [], [], [], []
        G = max(a.regions, 1)
        for k in range(1, len(ims)):
            fl, ok = flow(ims[0], ims[k]); fl_np, ok_np = fl.cpu().numpy(), ok.cpu().numpy()
            flows.append((fl, ok))
            p0 = textured_sample(ims[0], ok_np)
            if len(p0) > a.n_corr:
                p0 = p0[rng.choice(len(p0), a.n_corr, replace=False)]
            xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
            q = p0 + fl_np[yi, xi].astype(np.float64)
            u, v = U[yi, xi], V[yi, xi]
            data.append((u, v, rho0[yi, xi], pc[0] * u + pc[1] * v + pc[2], q, f0, c))
            rids.append(np.minimum(G - 1, (p0[:, 1] * G / ih).astype(int)) * G + np.minimum(G - 1, (p0[:, 0] * G / iw).astype(int)))
            cls.append(classical_stats(p0, q, f0, c))
            rot.append(rotation_free_focal(p0, q, f0, c) if len(p0) >= 30 else (0.0, f0))
        nf = len(data)
        if nf == 0:                                               # one frame: no parallax, keep the model depth
            print(f"  single-frame sequence (n_frames={len(ims)}): {key[-80:]}", flush=True)
            z["ra_flag"] = np.int8(0); z["ra_start"] = "rba"; z["ra_runtime_s"] = np.float32(time.time() - t0)
            np.savez_compressed(of, **z)
            continue
        # camera inits: the model's relative cameras, and small translations along +-x
        Rm = [quat_to_R(qq) for qq in z["cam_quats"].astype(np.float64)]
        cam_model = []
        for k in range(1, nf + 1):
            Rk = Rm[k].T @ Rm[0]; tk = Rm[k].T @ (z["cam_trans"][0] - z["cam_trans"][k])
            cam_model.append(np.r_[cv2.Rodrigues(Rk)[0].ravel(), tk])
        starts = []
        for lam0 in (1.0, 0.0, -1.0):
            starts.append(np.r_[lam0, 0, 0, 0, np.concatenate(cam_model)])
        best = None
        for x0 in starts:
            try:
                r = solve(data, nf, x0, pri)
            except Exception as e:
                continue
            if best is None or r.cost < best.cost:
                best = r
        lam, da, db, lfs, cams = unpack(best.x, nf)               # the free fit (diagnostics; the output in continuous mode)
        errs = per_frame_err(best.x, data, nf)
        evid = [(er > a.rot_abs_px) and (er > e + a.rot_margin_px) for (er, _), e in zip(rot, errs)]
        fit_ok = float(np.median(errs)) <= a.fit_max_px      # goodness of fit: the relief family must explain the motion
        gate = bool(any(evid) and fit_ok)
        change, out = gate, (lam, da, db, lfs, cams)
        if a.decision == "select":
            # Model selection: the model's relief (lam 1) vs flat (lam 0) vs flipped (lam -1), each with its own cameras,
            # slant and focal. A free lam shrinks towards 0 wherever the model's relief is partly wrong (regression
            # dilution), which flattens real scenes; here the output changes only when an alternative explains the
            # motion better than the model's own relief by a likelihood ratio above lr_thresh.
            hyp = {}
            for h in (1.0, 0.0, -1.0):
                fits = []
                for x0 in (np.r_[h, best.x[1:]], np.r_[h, 0, 0, 0, np.concatenate(cam_model)]):
                    try:
                        fits.append(solve(data, nf, x0, pri, max_nfev=a.hyp_nfev, lam_fix=h).x)
                    except Exception:
                        pass
                fits = fits or [np.r_[h, best.x[1:]]]
                costs = [data_cost(x, data, nf) for x in fits]
                j = int(np.argmin([cc[0] for cc in costs]))
                hyp[h] = (fits[j], costs[j][0], costs[j][1])
            rmin = min(hyp.values(), key=lambda t: t[1])[2]
            sig = max(1.4826 * float(np.median(np.abs(rmin))), 0.1)    # robust residual scale (px)
            lr = {h: 2 * (hyp[1.0][1] - hyp[h][1]) / sig ** 2 for h in (0.0, -1.0)}
            se = lam_se(best.x, data, nf, (ih, iw))
            z["rba_lam_se"] = np.array([lam, se], dtype=np.float32)
            if G > 1:
                # region gains: a single gain flattens a real scene whose model relief is wrong in parts; per-region gains
                # keep the parts that the motion supports (diagnostic fields; the decision rule is applied offline)
                K = G * G
                cnt = np.bincount(np.concatenate(rids), minlength=K)
                lo = np.r_[np.full(K, -2.0), -np.inf, -np.inf, np.log(0.8), -np.inf * np.ones(6 * nf)]
                hi = np.r_[np.full(K, 3.0), np.inf, np.inf, np.log(1.25), np.inf * np.ones(6 * nf)]
                x0 = np.clip(np.r_[np.full(K, lam), best.x[1:]], lo + 1e-9, hi - 1e-9)
                try:
                    rk = least_squares(residuals_regions, x0, args=(data, rids, nf, K, pri), loss="huber", f_scale=1.0,
                                       method="trf", max_nfev=a.hyp_nfev, x_scale="jac", bounds=(lo, hi))
                    lamk, ck = rk.x[:K], 2 * rk.cost
                except Exception:
                    lamk, ck = np.full(K, np.nan), np.nan
                z["rba_regions"] = np.c_[lamk, cnt].astype(np.float32)
                z["rba_regions_cost"] = np.float32(ck)
            if a.se_z is not None:                                    # correlation-aware rule: lam confidently < 1/2
                pick = -1.0 if lam < -0.5 else 0.0
                change = gate and (lam + a.se_z * se < 0.5)
            else:
                pick = max(lr, key=lr.get)
                change = gate and lr[pick] > a.lr_thresh
            if change:
                out = unpack(hyp[pick][0], nf)
            z["rba_hyp"] = np.array([data_cost(best.x, data, nf)[0], hyp[1.0][1], hyp[0.0][1], hyp[-1.0][1], sig,
                                     lr[0.0], lr[-1.0], len(rmin)], dtype=np.float32)   # costs free/1/0/-1, sigma, LR0, LR-1, n
            z["rba_hyp_params"] = np.array([[h, hyp[h][0][1], hyp[h][0][2], np.exp(hyp[h][0][3])] for h in (1.0, 0.0, -1.0)],
                                           dtype=np.float32)
        lam_o, da_o, db_o, lfs_o, cams = out
        if change:
            fs = np.exp(lfs_o)
            Dout = relief_depth(rho0, U, V, pc, lam_o, da_o, db_o, fs)
            if a.refine == "sweep":
                Kf = np.array([[f0 * fs, 0, c[0]], [0, f0 * fs, c[1]], [0, 0, 1.0]])
                poses = [(cv2.Rodrigues(cams[k, :3].reshape(3, 1))[0], cams[k, 3:]) if evid[k] else (None, None) for k in range(nf)]
                a2 = argparse.Namespace(**vars(a)); a2.mode = "sweep"
                Dout, _, _ = refine_frame0_sweep(Dout, conf0, flows, poses, Kf, a2, device)
            flag = 1
        else:
            Dout, flag = D0.astype(np.float32), 0
        z["depth_z"] = z["depth_z"].copy(); z["depth_z"][0] = Dout
        if any(evid) and not fit_ok:
            flag = 2                                              # evidence present but the family does not fit: abstain
        elif gate and not change:
            flag = 3                                              # evidence, but the test kept the model's relief
        z["ra_flag"] = np.int8(flag); z["ra_start"] = "rba"; z["rba_gate"] = np.int8(gate)
        z["cls_stats"] = np.array(cls, dtype=np.float32)          # per frame: rH, rF, ORB R_H, GRIC(H)-GRIC(F)/n, H/E, off-plane
        z["rba_decision"] = np.float32(lam_o if change else 1.0)
        z["rba_params"] = np.array([lam, da, db, np.exp(lfs), best.cost], dtype=np.float32)
        z["rba_info"] = np.array([[k + 1, rot[k][0], errs[k], float(evid[k])] for k in range(nf)], dtype=np.float32)
        z["ra_runtime_s"] = np.float32(time.time() - t0)
        mp = os.path.join(sd, "meta.json")
        if os.path.exists(mp):
            import ast
            m = json.load(open(mp))
            if "cams" in m:
                cs = m["cams"] if isinstance(m["cams"], list) else ast.literal_eval(m["cams"])
                pe = [(k + 1,) + pose_error(cv2.Rodrigues(cams[k, :3].reshape(3, 1))[0], cams[k, 3:],
                                            np.array(cs[k + 1]["R_cw"]), np.array(cs[k + 1]["t_cw"])) for k in range(nf)]
                z["ra_pose_err"] = np.array(pe, dtype=np.float32)
        np.savez_compressed(of, **z)
        if i % a.log_every == 0:
            lrs = np.round(z["rba_hyp"][5:7], 1).tolist() if "rba_hyp" in z else "-"
            print(f"  {i}/{len(seqs)} {key[-55:]} lam={lam:.2f} slant=({da:.3f},{db:.3f}) fs={np.exp(lfs):.3f} flag={flag} "
                  f"dec={float(z['rba_decision']):.0f} lr0/lr-1={lrs} "
                  f"rot_err={[round(r[0], 2) for r in rot]} fit_err={[round(e, 2) for e in errs]} {time.time() - t0:.1f}s", flush=True)
    print("[refine_ba] done", flush=True)


if __name__ == "__main__":
    main()
