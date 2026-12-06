"""Region-level RBA-select (A1): decide flat vs 3D per image segment, so that a flat picture, screen or poster that occupies
part of frame 0 inside a real 3D scene is flattened while the rest of frame 0 keeps the model's depth bit for bit.

Per sequence (frames 0..V-1 and a 3D foundation model's outputs from run_models.py):
 1. Dense RAFT flow 0 -> k with a forward-backward check (refine_mc.Flow), on the model's depth grid.
 2. Segments (camera-free multi-homography clustering of the flow): sequential RANSAC on textured frame-0 grid points
    whose flow is valid in every frame. A candidate plane is one homography per frame pair, fitted to 4 nearby points; a
    point is an inlier when its transfer error is below thr_px in every frame. The largest spatially connected inlier set
    (least-squares refit) is a segment; repeat on the remaining points. Pixel mask of a segment = connected pixels whose
    dense flow fits its homographies in every valid frame (closed, holes filled with unexplained pixels only). The rest of
    the frame is the remainder. A picture is coplanar with the wall it hangs on, so the two form one (flat) segment.
 3. Joint fit with shared cameras (6-DoF per frame k >= 1, one focal scale), robust (Huber, 1 px) least squares: the
    remainder keeps the relief family of refine_ba.py (gain lam_r about the model's layout plane, slant), and segment j
    has its own gain about its own layout plane plus a free plane correction,
        rho_j(x) = pi_j(x) + lam_j (rho0(x) - pi_j(x)) + rbar_j (a_j u + b_j v + c_j),
    rho0 = 1 / model depth, pi_j = affine least-squares fit of rho0 on segment j, rbar_j = mean rho0 on it; lam_j = 1 is the
    model's relief, lam_j = 0 a free plane (a picture at its own depth). Priors as refine_ba (gains N(1, 0.5^2), focal scale
    N(1, 0.1^2)) and N(0, 1) on the plane correction.
 4. Per segment, cameras and focal fixed at the joint fit: Huber cost of the segment's correspondences with lam_j = 1 and
    with lam_j = 0 (plane correction refit in both) and the deviance D_j = 2 (C1 - C0) / sigma^2 (sigma = robust residual
    scale of the joint fit, as refine_ba); the free-gain fit; the median parallax (px) between the lam 1 and lam 0
    predictions (how much relief the model claims there); sub-cell gains on a 3x3 grid over the segment's bounding box
    (plane shared, one gain per cell with >= 50 points; a cell votes when its claimed parallax is >= 0.5 px).
 5. Translation-evidence gate per sequence, as refine_ba: a frame carries evidence when its pure-rotation misfit (free
    focal) exceeds 0.8 px and the joint fit's by 0.3 px; the joint fit's median residual must be <= 1.5 px.
Output (decision-free, like refine_ba --lr_thresh inf): the segment label map, per-segment statistics and flat-plane
parameters (one small npz per sequence). rba_region_eval.py applies a rule frozen on dev: the segments it selects become
rho := pi_j + rbar_j (a u + b v + c) on their pixels, every other pixel keeps the model's depth. The plane is exactly flat;
its absolute depth carries the joint fit's few-percent focal/relief (bas-relief) ambiguity at small baselines
(test_rba_region.py).
"""
import argparse, json, os, time, zlib
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.ndimage import binary_fill_holes

STEP, GRAD = 4, 4.0
SEG_COLS = ["n_res", "area_px", "D", "C1", "C0", "lam_free", "delta_px", "med_res1", "med_res0", "max_sub_lam",
            "n_sub_vote", "min_sub_lam", "a0", "b0", "c0", "rbar", "pi0", "pi1", "pi2", "lam_joint", "h_err_med",
            "cx", "cy", "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1", "n_support"]


# ----------------------------------------------------------------------------- segments

def grid_points(img0, h, w, step=STEP, grad_thr=GRAD):
    """Frame-0 grid pixels (as refine_ra.textured_sample: step 4, Sobel magnitude / 4 > 4) and their grid indices."""
    if img0 is None:
        tex = None
    else:
        g = cv2.cvtColor(img0, cv2.COLOR_RGB2GRAY).astype(np.float32)
        tex = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 4.0 > grad_thr
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    keep = np.ones(ys.shape, bool) if tex is None else tex[ys, xs]
    gi = np.stack(np.nonzero(keep), 1)
    return np.stack([xs[keep], ys[keep]], 1).astype(np.float64), gi, ys.shape


def transfer(H, p):
    ph = np.c_[p, np.ones(len(p))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return ph[:, :2] / ph[:, 2:3]


def h_err(Hs, p, qs):
    """Max over frames of the homography transfer error (px) of every point."""
    return np.max([np.linalg.norm(transfer(H, p) - q, axis=1) for H, q in zip(Hs, qs)], 0)


def multi_homography(p0, qs, gi, gshape, rng, thr=1.0, max_seg=8, trials=300, radius=64.0, min_frac=0.02, min_pts=150):
    """Sequential RANSAC for planar segments over all frames jointly (points valid in every frame). Returns
    [(homographies, support point indices, median transfer error)]."""
    S = np.arange(len(p0))
    nmin = max(min_pts, int(min_frac * len(S)))
    segs = []
    for _ in range(max_seg):
        if len(S) < nmin:
            break
        tree = cKDTree(p0[S])
        sub = S if len(S) <= 3000 else rng.choice(S, 3000, replace=False)
        best = (0, None)
        for _ in range(trials):
            nb = tree.query_ball_point(p0[S[rng.integers(len(S))]], radius)
            if len(nb) < 4:
                continue
            pick = S[rng.choice(nb, 4, replace=False)]
            try:
                Hs = [cv2.getPerspectiveTransform(p0[pick].astype(np.float32), q[pick].astype(np.float32)) for q in qs]
            except cv2.error:
                continue
            e = h_err(Hs, p0[sub], [q[sub] for q in qs])
            k = int(np.sum(e < thr))
            if k > best[0]:
                best = (k, Hs)
        if best[1] is None:
            break
        Hs = best[1]
        for _ in range(3):                                            # least-squares refit on the inliers
            inl = S[h_err(Hs, p0[S], [q[S] for q in qs]) < thr]
            if len(inl) < 8:
                break
            Hn = [cv2.findHomography(p0[inl].astype(np.float32), q[inl].astype(np.float32), 0)[0] for q in qs]
            if any(H is None for H in Hn):
                break
            Hs = Hn
        e = h_err(Hs, p0[S], [q[S] for q in qs]); inl = S[e < thr]
        img = np.zeros(gshape, np.uint8); img[gi[inl, 0], gi[inl, 1]] = 1
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab = cv2.connectedComponents(img, connectivity=8)
        if n < 2:
            break
        li = lab[gi[inl, 0], gi[inl, 1]]
        cnt = np.bincount(li, minlength=n); cnt[0] = 0
        segp = inl[li == int(np.argmax(cnt))]
        if len(segp) < nmin:
            break
        segs.append((Hs, segp, float(np.median(h_err(Hs, p0[segp], [q[segp] for q in qs])))))
        S = np.setdiff1d(S, segp)
    return segs


def dense_labels(segs, flows, oks, p0, thr=1.0):
    """Pixel label map: 0 = remainder, j + 1 = segment j (see module docstring)."""
    nf, h, w = oks.shape
    yy, xx = np.mgrid[0:h, 0:w]
    P = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float64)
    nval = oks.reshape(nf, -1).sum(0)
    best = np.full(h * w, np.inf); lab = np.full(h * w, -1)
    for j, (Hs, _, _) in enumerate(segs):
        emax = np.zeros(h * w)
        for H, fl, ok in zip(Hs, flows, oks):
            e = np.linalg.norm(transfer(H, P) - (P + fl.reshape(-1, 2)), axis=1)
            emax = np.maximum(emax, np.where(ok.ravel(), np.nan_to_num(e, nan=1e9), 0))
        fit = (emax < thr) & (nval > 0) & (emax < best)
        lab[fit] = j; best[fit] = emax[fit]
    lab = lab.reshape(h, w)
    out = np.zeros((h, w), np.uint8)
    for j, (_, sp, _) in enumerate(segs):
        m = cv2.morphologyEx((lab == j).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, cl = cv2.connectedComponents(m, connectivity=8)
        keep = np.unique(cl[p0[sp, 1].astype(int), p0[sp, 0].astype(int)]); keep = keep[keep > 0]
        m = binary_fill_holes(np.isin(cl, keep)) & ((lab == j) | (lab == -1))
        out[m & (out == 0)] = j + 1
    return out


# ----------------------------------------------------------------------------- relief model with shared cameras

def project(rho, uu, vv, cam, f, c):
    X = np.stack([uu / rho, vv / rho, 1 / rho], 1)
    R, _ = cv2.Rodrigues(cam[:3].reshape(3, 1))
    Xk = X @ R.T + cam[3:]
    z = np.maximum(Xk[:, 2], 1e-6)
    return f * Xk[:, 0] / z + c[0], f * Xk[:, 1] / z + c[1]


def rho_joint(d, fs, rem, S):
    uu, vv = d["u"] / fs, d["v"] / fs
    lam_r, da, db = rem
    rho = (1 - lam_r) * (d["pip"] + da * uu + db * vv) + lam_r * d["rho0"]
    s = d["g"] >= 0
    if s.any():
        L, A, B, C = S[d["g"][s]].T
        rho[s] = d["pij"][s] + L * (d["rho0"][s] - d["pij"][s]) + d["rbar"][s] * (A * uu[s] + B * vv[s] + C)
    return np.maximum(rho, 1e-6), uu, vv


def resid_joint(p, data, nf, K, pri):
    cams = p[:6 * nf].reshape(nf, 6); lfs = p[6 * nf]; rem = p[6 * nf + 1:6 * nf + 4]; S = p[6 * nf + 4:].reshape(K, 4)
    fs = np.exp(lfs)
    out = []
    for k, d in enumerate(data):
        rho, uu, vv = rho_joint(d, fs, rem, S)
        x, y = project(rho, uu, vv, cams[k], d["f0"] * fs, d["c"])
        out.append(x - d["q"][:, 0]); out.append(y - d["q"][:, 1])
    out.append(np.r_[(rem[0] - 1) / pri["lam_sd"], lfs / pri["fs_sd"], (S[:, 0] - 1) / pri["lam_sd"], S[:, 1:].ravel() / pri["pl_sd"]])
    return np.concatenate(out)


def jac_pattern(data, nf, K):
    rows, cols = [], []
    r0 = 0
    npar = 6 * nf + 4 + 4 * K
    for k, d in enumerate(data):
        n = len(d["u"]); g = d["g"]
        for _ in range(2):
            rr = np.arange(r0, r0 + n)
            for cc in list(range(6 * k, 6 * k + 6)) + [6 * nf]:
                rows.append(rr); cols.append(np.full(n, cc))
            rm = rr[g < 0]
            for cc in range(6 * nf + 1, 6 * nf + 4):
                rows.append(rm); cols.append(np.full(len(rm), cc))
            sg = g >= 0
            for e in range(4):
                rows.append(rr[sg]); cols.append(6 * nf + 4 + 4 * g[sg] + e)
            r0 += n
    pr = np.arange(r0, r0 + 2 + 4 * K)
    pc = np.r_[6 * nf + 1, 6 * nf, 6 * nf + 4 + 4 * np.arange(K), (6 * nf + 4 + 4 * np.arange(K)[:, None] + np.arange(1, 4)).ravel()]
    rows.append(pr); cols.append(pc)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(r0 + 2 + 4 * K, npar)).tocsr()


def huber_cost(r):
    zz = r * r
    return 0.5 * float(np.sum(np.where(zz <= 1, zz, 2 * np.sqrt(zz) - 1)))


def seg_data(data, j, cells=None):
    out = []
    for d in data:
        s = d["g"] == j
        e = {k: d[k][s] for k in ("u", "v", "rho0", "pij", "rbar")}
        e.update(q=d["q"][s], f0=d["f0"], c=d["c"], x=d["px"][s])
        if cells is not None:
            e["cell"] = cells(d["px"][s])
        out.append(e)
    return out


def seg_resid(pp, sd, cams, fs, mode, pri, with_prior=True):
    """Residuals of one segment's correspondences with the cameras fixed. mode: 1.0 / 0.0 (gain pinned), 'free' (one
    gain), 'cells' (one gain per sub-cell, pp[3:]). pp[:3] = plane correction (a, b, c)."""
    a, b, c = pp[:3]
    out = []
    for k, d in enumerate(sd):
        if not len(d["u"]):
            continue
        L = mode if isinstance(mode, float) else (pp[3] if mode == "free" else pp[3:][d["cell"]])
        uu, vv = d["u"] / fs, d["v"] / fs
        rho = np.maximum(d["pij"] + L * (d["rho0"] - d["pij"]) + d["rbar"] * (a * uu + b * vv + c), 1e-6)
        x, y = project(rho, uu, vv, cams[k], d["f0"] * fs, d["c"])
        out.append(x - d["q"][:, 0]); out.append(y - d["q"][:, 1])
    if with_prior:
        out.append(np.asarray(pp[:3]) / pri["pl_sd"])
    return np.concatenate(out)


def seg_pred(pp, sd, cams, fs, L):
    out = []
    for k, d in enumerate(sd):
        uu, vv = d["u"] / fs, d["v"] / fs
        rho = np.maximum(d["pij"] + L * (d["rho0"] - d["pij"]) + d["rbar"] * (pp[0] * uu + pp[1] * vv + pp[2]), 1e-6)
        out.append(np.stack(project(rho, uu, vv, cams[k], d["f0"] * fs, d["c"]), 1))
    return out


def fit_seg(sd, cams, fs, mode, pri, x0, nfev=60):
    lo = np.r_[-np.inf * np.ones(3), np.full(len(x0) - 3, -2.0)]; hi = np.r_[np.inf * np.ones(3), np.full(len(x0) - 3, 3.0)]
    r = least_squares(seg_resid, np.clip(x0, lo + 1e-9, hi - 1e-9), args=(sd, cams, fs, mode, pri), loss="huber", f_scale=1.0,
                      method="trf", x_scale="jac", max_nfev=nfev, bounds=(lo, hi))
    res = seg_resid(r.x, sd, cams, fs, mode, pri, with_prior=False)
    return r.x, huber_cost(res), res


# ----------------------------------------------------------------------------- one sequence

def analyse(img0, flows, oks, D0, f0, c, U, V, rho0, pc, cam_model, rng, a):
    """Segments, joint fit and per-segment tests for one sequence. flows [nf,h,w,2], oks [nf,h,w] (numpy)."""
    from refine_ra import rotation_free_focal
    nf, h, w = oks.shape
    p0, gi, gshape = grid_points(img0, h, w)
    xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
    okp = oks[:, yi, xi].T                                            # [N, nf]
    qs = [p0 + flows[k][yi, xi].astype(np.float64) for k in range(nf)]
    allv = okp.all(1)
    segs = multi_homography(p0[allv], [q[allv] for q in qs], gi[allv], gshape, rng, thr=a.thr_px, max_seg=a.max_seg)
    sidx = np.flatnonzero(allv)
    segs = [(Hs, sidx[sp], e) for Hs, sp, e in segs]
    lab = dense_labels(segs, flows, oks, p0, thr=a.thr_px) if segs else np.zeros((h, w), np.uint8)
    K = int(lab.max())
    ids = [j for j in range(K) if (lab == j + 1).sum() >= 0.005 * h * w]   # drop slivers left after overlap resolution
    remap = np.zeros(K + 1, np.uint8)
    for n_, j in enumerate(ids):
        remap[j + 1] = n_ + 1
    lab = remap[lab]; segs = [segs[j] for j in ids]; K = len(ids)
    # layout plane of every segment (affine LS fit of rho0 in normalised coordinates)
    pis, rbars = [], []
    for j in range(K):
        m = lab == j + 1
        A = np.c_[U[m], V[m], np.ones(m.sum())]
        pis.append(np.linalg.lstsq(A, rho0[m], rcond=None)[0]); rbars.append(float(rho0[m].mean()))
    pis = np.array(pis).reshape(K, 3); rbars = np.array(rbars)
    data, rot = [], []
    for k in range(nf):
        sel = np.flatnonzero(okp[:, k])
        if len(sel) > a.n_corr:
            sel = np.sort(rng.choice(sel, a.n_corr, replace=False))
        pk, qk = p0[sel], qs[k][sel]
        x_, y_ = pk[:, 0].astype(int), pk[:, 1].astype(int)
        g = lab[y_, x_].astype(int) - 1
        u, v = U[y_, x_], V[y_, x_]
        pij = np.where(g >= 0, (pis[np.maximum(g, 0)] * np.c_[u, v, np.ones(len(u))]).sum(1), 0.0) if K else np.zeros(len(u))
        data.append(dict(u=u, v=v, rho0=rho0[y_, x_], pip=pc[0] * u + pc[1] * v + pc[2], g=g, pij=pij,
                         rbar=np.where(g >= 0, rbars[np.maximum(g, 0)] if K else 0.0, 0.0), q=qk, f0=f0, c=c, px=pk))
        rot.append(rotation_free_focal(pk, qk, f0, c) if len(pk) >= 30 else (0.0, f0))
    pri = {"lam_sd": a.lam_sd, "fs_sd": a.fs_sd, "pl_sd": a.pl_sd}
    npar = 6 * nf + 4 + 4 * K
    lo = np.r_[-np.inf * np.ones(6 * nf), np.log(0.8), -2.0, -np.inf, -np.inf, np.tile([-2.0, -np.inf, -np.inf, -np.inf], K)]
    hi = np.r_[np.inf * np.ones(6 * nf), np.log(1.25), 3.0, np.inf, np.inf, np.tile([3.0, np.inf, np.inf, np.inf], K)]
    sp = jac_pattern(data, nf, K)
    best = None
    for lam0 in ((1.0, 0.0) if K else (1.0,)):
        x0 = np.r_[np.concatenate(cam_model), 0.0, 1.0, 0.0, 0.0, np.tile([lam0, 0.0, 0.0, 0.0], K)]
        try:
            r = least_squares(resid_joint, np.clip(x0, lo + 1e-9, hi - 1e-9), args=(data, nf, K, pri), loss="huber", f_scale=1.0,
                              method="trf", x_scale="jac", max_nfev=a.nfev, bounds=(lo, hi), jac_sparsity=sp)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:                                                  # no start converged: no segments, gate closed
        return dict(seg_labels=np.zeros((h, w), np.uint8), seg_stats=np.zeros((0, len(SEG_COLS)), np.float32),
                    seg_H=np.zeros((0, nf, 3, 3), np.float32), seg_joint=np.zeros(0), seg_fs=np.float32(1), seg_sigma=np.float32(0),
                    seg_gate_info=np.zeros((nf, 4), np.float32), seg_gate=np.int8(0), seg_fit_ok=np.int8(0),
                    seg_n_pts=np.array([len(d["u"]) for d in data], np.int32), seg_n_grid=np.int32(len(p0)), seg_n_allvalid=np.int32(allv.sum()))
    p = best.x
    cams = p[:6 * nf].reshape(nf, 6); fs = float(np.exp(p[6 * nf])); Sj = p[6 * nf + 4:].reshape(K, 4)
    res = resid_joint(p, data, nf, K, pri)[:-(2 + 4 * K)]
    sig = max(1.4826 * float(np.median(np.abs(res))), 0.1)
    errs, i0 = [], 0
    for d in data:
        n = len(d["u"]); errs.append(float(np.median(np.hypot(res[i0:i0 + n], res[i0 + n:i0 + 2 * n])))); i0 += 2 * n
    evid = [(er > a.rot_abs_px) and (er > e + a.rot_margin_px) for (er, _), e in zip(rot, errs)]
    fit_ok = float(np.median(errs)) <= a.fit_max_px
    stats = np.full((K, len(SEG_COLS)), np.nan, np.float32)
    for j in range(K):
        m = lab == j + 1
        ys_, xs_ = np.nonzero(m)
        bx0, by0, bx1, by1 = xs_.min(), ys_.min(), xs_.max() + 1, ys_.max() + 1
        cell_of = lambda px: (np.clip(((px[:, 1] - by0) * 3 / max(by1 - by0, 1)).astype(int), 0, 2) * 3
                              + np.clip(((px[:, 0] - bx0) * 3 / max(bx1 - bx0, 1)).astype(int), 0, 2))
        sd = seg_data(data, j, cell_of)
        n_res = sum(len(d["u"]) for d in sd)
        row = dict(n_res=n_res, area_px=float(m.sum()), rbar=rbars[j], pi0=pis[j, 0], pi1=pis[j, 1], pi2=pis[j, 2],
                   lam_joint=Sj[j, 0], h_err_med=segs[j][2], cx=float(xs_.mean()), cy=float(ys_.mean()),
                   bbox_x0=bx0, bbox_y0=by0, bbox_x1=bx1, bbox_y1=by1, n_support=len(segs[j][1]))
        if n_res >= 30:
            x1, C1, r1 = fit_seg(sd, cams, fs, 1.0, pri, Sj[j, 1:])
            x0_, C0, r0_ = fit_seg(sd, cams, fs, 0.0, pri, Sj[j, 1:])
            xf, _, _ = fit_seg(sd, cams, fs, "free", pri, np.r_[Sj[j, 1:], Sj[j, 0]])
            d1, d0 = seg_pred(x0_, sd, cams, fs, 1.0), seg_pred(x0_, sd, cams, fs, 0.0)
            disp = np.concatenate([np.linalg.norm(a1 - b0, axis=1) for a1, b0 in zip(d1, d0)])
            row.update(D=2 * (C1 - C0) / sig ** 2, C1=C1, C0=C0, lam_free=xf[3], delta_px=float(np.median(disp)),
                       med_res1=float(np.median(np.abs(r1))), med_res0=float(np.median(np.abs(r0_))), a0=x0_[0], b0=x0_[1], c0=x0_[2])
            cells = np.concatenate([d["cell"] for d in sd])
            cnt = np.bincount(cells, minlength=9)
            good = np.flatnonzero(cnt >= 50)
            if len(good):
                cmap = np.full(9, -1); cmap[good] = np.arange(len(good))
                sdc = [dict(d, **{k_: d[k_][cmap[d["cell"]] >= 0] for k_ in ("u", "v", "rho0", "pij", "rbar", "q", "x")},
                            cell=cmap[d["cell"]][cmap[d["cell"]] >= 0]) for d in sd]
                xc, _, _ = fit_seg(sdc, cams, fs, "cells", pri, np.r_[x0_, np.full(len(good), 0.5)])
                dc1, dc0 = seg_pred(xc[:3], sdc, cams, fs, 1.0), seg_pred(xc[:3], sdc, cams, fs, 0.0)
                dd = np.concatenate([np.linalg.norm(a1 - b0, axis=1) for a1, b0 in zip(dc1, dc0)])
                cc = np.concatenate([d["cell"] for d in sdc])
                vote = [ci for ci in range(len(good)) if (cc == ci).any() and np.median(dd[cc == ci]) >= a.cell_px]
                lam_c = xc[3:]
                row.update(max_sub_lam=float(np.max(lam_c[vote])) if vote else np.nan, n_sub_vote=len(vote),
                           min_sub_lam=float(np.min(lam_c[vote])) if vote else np.nan)
        stats[j] = [row.get(k_, np.nan) for k_ in SEG_COLS]
    return dict(seg_labels=lab, seg_stats=stats, seg_H=np.array([np.stack(s[0]) for s in segs]).reshape(K, nf, 3, 3).astype(np.float32),
                seg_joint=p.astype(np.float64), seg_fs=np.float32(fs), seg_sigma=np.float32(sig),
                seg_gate_info=np.array([[k + 1, rot[k][0], errs[k], float(evid[k])] for k in range(nf)], np.float32),
                seg_gate=np.int8(bool(any(evid) and fit_ok)), seg_fit_ok=np.int8(fit_ok),
                seg_n_pts=np.array([len(d["u"]) for d in data], np.int32), seg_n_grid=np.int32(len(p0)), seg_n_allvalid=np.int32(allv.sum()))


def model_cams(z, nf):
    """The model's relative cameras of frames 1..nf (as refine_ba.py's camera init)."""
    from refine_mc import quat_to_R
    Rm = [quat_to_R(qq) for qq in z["cam_quats"].astype(np.float64)]
    out = []
    for k in range(1, nf + 1):
        Rk = Rm[k].T @ Rm[0]; tk = Rm[k].T @ (z["cam_trans"][0] - z["cam_trans"][k])
        out.append(np.r_[cv2.Rodrigues(Rk)[0].ravel(), tk])
    return out


def flat_depth(z, st, fs, lab, which):
    """Frame-0 depth with the segments `which` (0-based ids) replaced by their flat (lam 0) planes; every other pixel is
    the model's depth bit for bit."""
    from refine_ba import frame0_grid
    D0, f0, c, U, V, rho0, pc = frame0_grid(z)
    out = z["depth_z"][0].astype(np.float32).copy()
    ci = {k: i for i, k in enumerate(SEG_COLS)}
    for j in which:
        m = lab == j + 1
        s = st[j]
        rho = s[ci["pi0"]] * U[m] + s[ci["pi1"]] * V[m] + s[ci["pi2"]] + s[ci["rbar"]] * (s[ci["a0"]] * U[m] / fs + s[ci["b0"]] * V[m] / fs + s[ci["c0"]])
        out[m] = (1.0 / np.maximum(rho, 1e-6)).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True)
    ap.add_argument("--in_root", required=True); ap.add_argument("--model", default="vggt")
    ap.add_argument("--out_root", required=True); ap.add_argument("--out_model", default=None)
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--n_corr", type=int, default=2500, help="correspondences per frame for the joint fit")
    ap.add_argument("--thr_px", type=float, default=1.0, help="homography transfer error for segment membership")
    ap.add_argument("--max_seg", type=int, default=8)
    ap.add_argument("--lam_sd", type=float, default=0.5); ap.add_argument("--fs_sd", type=float, default=0.1)
    ap.add_argument("--pl_sd", type=float, default=1.0)
    ap.add_argument("--cell_px", type=float, default=0.5, help="a sub-cell votes when the model claims this much parallax there")
    ap.add_argument("--rot_margin_px", type=float, default=0.3); ap.add_argument("--rot_abs_px", type=float, default=0.8)
    ap.add_argument("--fit_max_px", type=float, default=1.5)
    ap.add_argument("--nfev", type=int, default=150)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true"); ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--device", default="cuda", help="RAFT device; cpu only for functional smoke tests (numbers are compared on H100)")
    a = ap.parse_args()
    import torch
    from refine_mc import Flow, load_frames
    from refine_ba import frame0_grid
    device = a.device
    out_dir = os.path.join(a.out_root, a.out_model or f"{a.model}_region"); os.makedirs(out_dir, exist_ok=True)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][a.shard::a.n_shards]
    flow = Flow(device)
    print(f"[rba_region] n_seq={len(seqs)} gpu={torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'} args={vars(a)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        src = os.path.join(a.in_root, a.model, key + ".npz"); of = os.path.join(out_dir, key + ".npz")
        if (a.skip_existing and os.path.exists(of)) or not os.path.exists(src):
            continue
        z = dict(np.load(src, allow_pickle=True))
        D0, f0, c, U, V, rho0, pc = frame0_grid(z)
        ih, iw = D0.shape; ims = load_frames(sd, a.res, hw=(ih, iw))
        t0 = time.time()
        fl, ok = [], []
        for k in range(1, len(ims)):
            f_, o_ = flow(ims[0], ims[k]); fl.append(f_.cpu().numpy()); ok.append(o_.cpu().numpy())
        if not fl:
            continue
        rng = np.random.default_rng(zlib.crc32(key.encode()))         # per sequence, independent of sharding and order
        out = analyse(ims[0], np.stack(fl), np.stack(ok), D0, f0, c, U, V, rho0, pc, model_cams(z, len(fl)), rng, a)
        out.update(seq_dir=sd, seg_cols=np.array(SEG_COLS), seg_runtime_s=np.float32(time.time() - t0), seg_args=json.dumps(vars(a)))
        np.savez_compressed(of, **out)
        if i % a.log_every == 0:
            print(f"  {i}/{len(seqs)} K={len(out['seg_stats'])} {time.time() - t0:.1f}s", flush=True)
    print("[rba_region] done", flush=True)


if __name__ == "__main__":
    main()
