"""P1: training-free, test-time correction of a feed-forward model's depth and cameras from dense flow (CPU).

Per window of V frames, every frame i gets a smooth, low-dimensional correction of the model's inverse depth
    rho_i(x) = rho0_i(x) * sum_r B_r(x) a_ir  +  sum_r B_r(x) d_ir          (B_r: n x n bilinear hat weights)
(n = 1: one gain and one offset, the scale-shift family), optionally plus a slanted plane b u + c v. Unknowns: the
coefficients of the corrected frames, a shared log focal scale and the cameras of frames 1..V-1 (frame 0 = world).
Data: RAFT correspondences (p1_flow.py cache) for every ordered pair (i, j) with i a corrected frame, robust (Huber, 1 px)
reprojection of frame-i pixels at depth 1 / rho_i into frame j. Shrinkage priors pull the coefficients towards the
model (a = 1, d = 0) with standard deviations sd_a, sd_d, so where parallax is weak the output stays the model's.
Units: inverse depth is divided by the median of the model's frame-0 inverse depth, translations scaled to match.
Variants (--variants, comma list):
  base            the model, unchanged
  cam             depth fixed (a = 1, d = 0), cameras + focal fitted (pose refinement on the model's depth)
  locN[:opts]     N x N field; opts joined by ':' : ref0 (only frame 0 corrected, pairs 0->k), plane (add b u + c v),
                  sa=<sd_a>, sd=<sd_d>, nofoc (focal fixed)
  tri             classical: cameras from 'cam', per-point inverse depth triangulated from all flows (no prior),
                  model depth (aligned) where a point has no valid flow; evaluated on the grid points only
Metrics per frame: AbsRel / delta<1.25 after per-frame median scaling (on all GT-valid pixels of the model grid, and on
the flow grid points), the window AbsRel with one median scale for all frames, and camera errors (rotation, translation
direction) for k >= 1.
Usage: p1_solve.py --list L --model M --model_root D --flow_dir F --out J [--variants ...] [--shard i --n_shards n]
"""
import argparse, json, os, time, zlib
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from p1_common import load_gt, key_of, model_rel_cams, rot_err, tdir_err, hat_basis, hat_basis_pts


def parse_variant(v):
    p = v.split(":")
    o = {"name": v, "kind": p[0], "ref0": "ref0" in p, "plane": "plane" in p, "foc": "nofoc" not in p,
         "sa": None, "sd": None}
    for q in p[1:]:
        if q.startswith("sa="):
            o["sa"] = float(q[3:])
        if q.startswith("sd="):
            o["sd"] = float(q[3:])
    if p[0].startswith("loc") or p[0].startswith("pow"):
        o["n"] = int(p[0][3:]); o["pow"] = p[0].startswith("pow")
        o["kind"] = "field"
    else:
        o["pow"] = False
    return o


class Window:
    """One window: model depth (normalised inverse depth) sampled at the flow points, GT, flows."""

    def __init__(self, sd, z, fl, n_pts, rng, grad_thr=4.0, gt_model=None, gt_cams_init=False):
        self.sd = sd
        G, K, gt, meta = load_gt(sd)
        self.G, self.gt_cams, self.meta = G, gt, meta
        H, W = [int(v) for v in fl["hw"]]
        self.H, self.W = H, W
        D = z["depth_z"].astype(np.float64)
        if gt_model is not None:                       # diagnostic: GT depth (relief ^ gamma) as the 'model'
            Gf = G.astype(np.float64).copy()
            for k in range(len(Gf)):
                bad = Gf[k] <= 1e-3
                if bad.any():
                    Gf[k][bad] = cv2.inpaint(np.where(bad, 0, Gf[k]).astype(np.float32), bad.astype(np.uint8), 5,
                                             cv2.INPAINT_TELEA)[bad]
            mG = np.median(Gf[0])
            D = mG * (Gf / mG) ** gt_model
            D = np.stack([cv2.resize(d, D.shape[1:][::-1]) for d in D]) if False else D
            z = dict(z); z["depth_z"] = D; z["res"] = D.shape[2]; z.pop("res_hw", None)
            z["focal_px"] = np.full(len(D), K[0, 0])
        self.V, hm, wm = D.shape
        self.hm, self.wm = hm, wm
        res_w = float(z["res_hw"][1]) if "res_hw" in z else float(z["res"])
        self.f0 = float(np.median(z["focal_px"])) * W / res_w      # stimulus pixels; one focal for the window
        self.c = np.array([(W - 1) / 2, (H - 1) / 2])
        rho = 1.0 / np.maximum(D, 1e-6)
        self.m0 = float(np.median(rho[0]))
        self.rho0 = rho / self.m0                                    # normalised model inverse depth, all frames
        self.cams0 = [(R, t * self.m0) for R, t in model_rel_cams(z)]
        if gt_model is not None and gt_cams_init:
            self.cams0 = [(R, t * self.m0) for R, t in gt]
        xy = fl["xy"].astype(np.float64)
        self.xy = xy
        self.pairs = [tuple(int(v) for v in p) for p in fl["pairs"]]
        self.flow = fl["flow"].astype(np.float64); self.ok = fl["ok"]; self.grad = fl["grad"].astype(np.float32)
        self.n_pts, self.rng, self.grad_thr = n_pts, rng, grad_thr
        self.idx_cache = {}
        self.f_thr, self.min_inl = 0.0, 0.5
        self.rho0_pts = np.stack([self.sample(self.rho0[i], xy) for i in range(self.V)])   # [V, P]

    def sample(self, img, xy):
        """Bilinear sample of a model-grid image at stimulus pixel coordinates."""
        xm = (xy[:, 0] + 0.5) * self.wm / self.W - 0.5; ym = (xy[:, 1] + 0.5) * self.hm / self.H - 0.5
        return map_coordinates(img, [ym, xm], order=1, mode="nearest")

    def pair_data(self, i, j):
        """Indices of the textured, consistent points of pair (i, j), subsampled (seeded, fixed per window)."""
        pi = self.pairs.index((i, j))
        idx_cache = self.idx_cache
        key = pi
        if key not in idx_cache:
            m = self.ok[pi] & (self.grad[i] > self.grad_thr)
            ii = np.flatnonzero(m)
            if self.f_thr > 0 and len(ii) >= 30:
                # pair screening: a rigid two-view model must explain the flow (fundamental-matrix RANSAC); drops pairs
                # where RAFT failed (frames far apart in these windows) and points that move independently
                p0 = self.xy[ii].astype(np.float32); p1 = (self.xy[ii] + self.flow[pi][ii]).astype(np.float32)
                F, inl = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, self.f_thr, 0.999)
                if F is None or inl is None or inl.mean() < self.min_inl:
                    ii = ii[:0]
                else:
                    ii = ii[inl.ravel().astype(bool)]
            if len(ii) > self.n_pts:
                ii = np.sort(self.rng.choice(ii, self.n_pts, replace=False))
            idx_cache[key] = ii
        ii = idx_cache[key]
        return ii, self.xy[ii] + self.flow[pi][ii]


def rodr(w):
    return cv2.Rodrigues(np.asarray(w, dtype=np.float64).reshape(3, 1))[0]


class Problem:
    def __init__(self, win, opt, sa, sd, cams_init=None, f_scale=1.0):
        self.w, self.o = win, opt
        self.f_scale = f_scale
        self.cap = 30.0
        V = win.V
        self.refs = [0] if opt["ref0"] else list(range(V))
        self.fixdepth = opt["kind"] == "cam"
        n = 1 if self.fixdepth else opt["n"]
        self.n = n; self.nb = n * n; self.npl = 2 if opt["plane"] else 0
        self.sa = opt["sa"] if opt["sa"] is not None else sa
        self.sd = opt["sd"] if opt["sd"] is not None else sd
        self.blocks = []                                             # (i, j, point idx, target q, basis at p)
        for i in self.refs:
            for j in range(V):
                if j == i or (i, j) not in win.pairs:
                    continue
                ii, q = win.pair_data(i, j)
                if len(ii) < 20:
                    continue
                Bp = hat_basis_pts(win.xy[ii, 0], win.xy[ii, 1], win.H, win.W, n)
                self.blocks.append((i, j, ii, q, Bp))
        self.npf = 0 if self.fixdepth else 2 * self.nb + self.npl   # field params per corrected frame
        self.stack()
        cams = cams_init if cams_init is not None else win.cams0
        x0 = []
        for _ in (self.refs if not self.fixdepth else []):
            x0 += [1.0] * self.nb + [0.0] * self.nb + [0.0] * self.npl
        x0 += [0.0]                                                  # log focal scale
        for k in range(1, V):
            x0 += list(cv2.Rodrigues(cams[k][0])[0].ravel()) + list(cams[k][1])
        self.x0 = np.array(x0)

    def unpack(self, x):
        V, o = self.w.V, 0
        fields = {}
        if not self.fixdepth:
            for i in self.refs:
                a = x[o:o + self.nb]; d = x[o + self.nb:o + 2 * self.nb]; pl = x[o + 2 * self.nb:o + self.npf]
                fields[i] = (a, d, pl); o += self.npf
        lfs = x[o] if self.o["foc"] else 0.0; o += 1
        cams = [(np.eye(3), np.zeros(3))]
        for k in range(1, V):
            cams.append((rodr(x[o:o + 3]), x[o + 3:o + 6])); o += 6
        return fields, lfs, cams

    def rho_pts(self, fields, i, ii, Bp, uu, vv):
        r0 = self.w.rho0_pts[i][ii]
        if i not in fields:
            return r0
        a, d, pl = fields[i]
        if self.o["pow"]:
            r = np.exp(Bp @ d) * r0 ** (Bp @ a)
        else:
            r = r0 * (Bp @ a) + Bp @ d
        if len(pl):
            r = r + pl[0] * uu + pl[1] * vv
        return r

    def stack(self):
        """Concatenate the blocks into flat per-point arrays (vectorised residuals)."""
        bl = self.blocks
        nb = self.nb
        self.P_i = np.concatenate([np.full(len(b[2]), b[0]) for b in bl]) if bl else np.zeros(0, int)
        self.P_j = np.concatenate([np.full(len(b[2]), b[1]) for b in bl]) if bl else np.zeros(0, int)
        self.P_b = np.concatenate([np.full(len(b[2]), n) for n, b in enumerate(bl)]) if bl else np.zeros(0, int)
        self.P_p = np.concatenate([self.w.xy[b[2]] for b in bl]) if bl else np.zeros((0, 2))
        self.P_q = np.concatenate([b[3] for b in bl]) if bl else np.zeros((0, 2))
        self.P_B = np.concatenate([b[4] for b in bl]) if bl else np.zeros((0, nb))
        self.P_r0 = np.concatenate([self.w.rho0_pts[b[0]][b[2]] for b in bl]) if bl else np.zeros(0)
        self.slot = {i: n for n, i in enumerate(self.refs)}

    def residuals(self, x, prior=True):
        fields, lfs, cams = self.unpack(x)
        f = self.w.f0 * np.exp(lfs); c = self.w.c
        p, q, Pi, Pj = self.P_p, self.P_q, self.P_i, self.P_j
        uu, vv = (p[:, 0] - c[0]) / f, (p[:, 1] - c[1]) / f
        rho = self.P_r0
        if fields:
            V = self.w.V
            A = np.ones((V, self.nb)); D = np.zeros((V, self.nb)); PL = np.zeros((V, 2))
            for i, (a, d, pl) in fields.items():
                A[i], D[i] = a, d
                if len(pl):
                    PL[i] = pl
            ga, gd = np.sum(self.P_B * A[Pi], 1), np.sum(self.P_B * D[Pi], 1)
            if self.o["pow"]:
                rho = np.exp(gd) * np.maximum(rho, 1e-6) ** ga
            else:
                rho = rho * ga + gd
            if self.npl:
                rho = rho + PL[Pi, 0] * uu + PL[Pi, 1] * vv
        rho = np.maximum(rho, 1e-4)
        Rs = np.stack([cm[0] for cm in cams]); ts = np.stack([cm[1] for cm in cams])
        Xi = np.stack([uu / rho, vv / rho, 1.0 / rho], 1)
        X0 = np.einsum("nk,nkl->nl", Xi - ts[Pi], Rs[Pi])               # Ri^T (Xi - ti)
        Xj = np.einsum("nkl,nl->nk", Rs[Pj], X0) + ts[Pj]
        zj = np.maximum(Xj[:, 2], 0.05)                                  # normalised units: median depth 1
        ex, ey = f * Xj[:, 0] / zj + c[0] - q[:, 0], f * Xj[:, 1] / zj + c[1] - q[:, 1]
        # cap (redescending): a point that projects behind camera j or far off is an outlier, not a 1e6 px residual
        out = [self.cap * np.tanh(ex / self.cap), self.cap * np.tanh(ey / self.cap)]
        if prior:
            pr = []
            for i, (a, d, pl) in fields.items():
                pr += list((a - 1.0) / self.sa) + list(d / self.sd) + list(pl / self.sd)
            if self.o["foc"]:
                pr.append(lfs / 0.1)
            out.append(np.array(pr))
        return np.concatenate(out)

    def pair_medians(self, x):
        r = self.residuals(x, prior=False); n = len(self.P_b)
        e = np.hypot(r[:n], r[n:2 * n])
        return np.array([np.median(e[self.P_b == b]) for b in range(len(self.blocks))])

    def prune(self, x, k=3.0, floor=6.0):
        """Drop pairs whose median residual at x is far above the others' (failed flow that passed the RANSAC screen)."""
        m = self.pair_medians(x)
        keep = m <= max(floor, k * np.median(m))
        self.blocks = [b for b, kp in zip(self.blocks, keep) if kp]
        self.stack()
        return int((~keep).sum())

    def bounds(self):
        lo, hi = np.full(len(self.x0), -np.inf), np.full(len(self.x0), np.inf)
        if not self.fixdepth:
            for n in range(len(self.refs)):
                o = n * self.npf
                if self.o["pow"]:
                    lo[o:o + self.nb], hi[o:o + self.nb] = 0.33, 3.0               # relief exponent
                    lo[o + self.nb:o + 2 * self.nb], hi[o + self.nb:o + 2 * self.nb] = -1.0, 1.0   # log scale
                else:
                    lo[o:o + self.nb], hi[o:o + self.nb] = 0.33, 3.0
                    lo[o + self.nb:o + 2 * self.nb], hi[o + self.nb:o + 2 * self.nb] = -0.5, 0.5
        lf = len(self.refs) * self.npf if not self.fixdepth else 0
        lo[lf], hi[lf] = np.log(0.7), np.log(1.4)
        return lo, hi

    def solve(self, max_nfev=60, sparse=False):
        lo, hi = self.bounds()
        x0 = np.clip(self.x0, lo + 1e-9, hi - 1e-9)
        kw = dict(loss="huber", f_scale=self.f_scale, method="trf", max_nfev=max_nfev, x_scale="jac", bounds=(lo, hi))
        if sparse:
            kw.update(jac_sparsity=self.sparsity(), tr_solver="lsmr")
        return least_squares(self.residuals, x0, **kw)


def dense_rho(win, fields, lfs, i, pw=False):
    """Corrected normalised inverse depth of frame i on the model grid."""
    r0 = win.rho0[i]
    if i not in fields:
        return r0
    a, d, pl = fields[i]
    n = int(round(np.sqrt(len(a))))
    B = hat_basis(win.hm, win.wm, n)
    if pw:
        r = np.exp(np.tensordot(d, B, 1)) * np.maximum(r0, 1e-6) ** np.tensordot(a, B, 1)
    else:
        r = r0 * np.tensordot(a, B, 1) + np.tensordot(d, B, 1)
    if len(pl):
        f = win.f0 * np.exp(lfs) * win.wm / win.W
        yy, xx = np.mgrid[0:win.hm, 0:win.wm]
        r = r + pl[0] * (xx - (win.wm - 1) / 2) / f + pl[1] * (yy - (win.hm - 1) / 2) / f
    return r


def triangulate(win, cams, lfs, i):
    """Per grid point of frame i: inverse depth from all flows i -> j by linear least squares (cameras fixed)."""
    f = win.f0 * np.exp(lfs); c = win.c
    P = len(win.xy)
    num, den = np.zeros(P), np.zeros(P)
    rays = np.c_[(win.xy - c) / f, np.ones(P)]
    Ri, ti = cams[i]
    for j in range(win.V):
        if j == i or (i, j) not in win.pairs:
            continue
        pi = win.pairs.index((i, j))
        ok = win.ok[pi] & (win.grad[i] > win.grad_thr)
        q = (win.xy + win.flow[pi] - c) / f                          # normalised target
        Rj, tj = cams[j]
        Rij = Rj @ Ri.T; tij = tj - Rij @ ti                          # x_j = Rij x_i + tij
        Rr = rays @ Rij.T
        for ax in (0, 1):
            aa = q[:, ax] * Rr[:, 2] - Rr[:, ax]                      # = rho * (tij_ax - q_ax tij_z)
            bb = tij[ax] - q[:, ax] * tij[2]
            num += np.where(ok, aa * bb, 0); den += np.where(ok, bb * bb, 0)
    rho = np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)
    good = (den > 0) & (rho > 1e-3)
    return np.where(good, rho, np.nan)


def metrics(win, rho_dense, rho_grid, cams, out):
    """rho_dense: list of V model-grid normalised inverse depths (or None); rho_grid: list of V grid-point arrays."""
    fr, frg = [], []
    allD, allG = [], []
    for k in range(win.V):
        Gk = win.G[k]
        if rho_dense is not None:
            Gm = cv2.resize(Gk, (win.wm, win.hm), interpolation=cv2.INTER_NEAREST) if Gk.shape != (win.hm, win.wm) else Gk
            D = 1.0 / np.maximum(rho_dense[k], 1e-4)
            m = (Gm > 1e-3) & np.isfinite(D)
            d, g = D[m], Gm[m].astype(np.float64)
            allD.append(d); allG.append(g)
            dd = d * np.median(g) / np.median(d)
            fr.append((float(np.mean(np.abs(dd - g) / g)), float(np.mean(np.maximum(dd / g, g / dd) < 1.25))))
        xi, yi = win.xy[:, 0].astype(int), win.xy[:, 1].astype(int)
        gg = Gk[yi, xi].astype(np.float64)
        D = 1.0 / np.maximum(rho_grid[k], 1e-4)
        m = (gg > 1e-3) & np.isfinite(D)
        d, g = D[m], gg[m]
        dd = d * np.median(g) / np.median(d)
        frg.append((float(np.mean(np.abs(dd - g) / g)), float(np.mean(np.maximum(dd / g, g / dd) < 1.25))))
    if rho_dense is not None:
        d, g = np.concatenate(allD), np.concatenate(allG)
        dd = d * np.median(g) / np.median(d)
        out["seq_absrel"] = float(np.mean(np.abs(dd - g) / g))
    out["frame"] = fr; out["grid"] = frg
    out["cam"] = [(rot_err(cams[k][0], win.gt_cams[k][0]), tdir_err(cams[k][1], win.gt_cams[k][1])) for k in range(1, win.V)]
    pc = []                                   # all pairs i < j: relative rotation / translation-direction error (RRA/RTA)
    for i in range(win.V):
        for j in range(i + 1, win.V):
            Rij = cams[j][0] @ cams[i][0].T; tij = cams[j][1] - Rij @ cams[i][1]
            Gij = win.gt_cams[j][0] @ win.gt_cams[i][0].T; gij = win.gt_cams[j][1] - Gij @ win.gt_cams[i][1]
            pc.append((rot_err(Rij, Gij), tdir_err(tij, gij), float(np.linalg.norm(gij))))
    out["pair_cam"] = pc
    return out


def run_window(win, variants, a):
    res = {}
    cam_fit = None
    for v in variants:
        o = parse_variant(v)
        t0 = time.time()
        out = {}
        if o["kind"] == "base":
            fields, lfs, cams = {}, 0.0, win.cams0
        elif o["kind"] == "tri":
            if cam_fit is None:
                pr = Problem(win, parse_variant("cam"), a.sa, a.sd, f_scale=a.huber); r = pr.solve(a.max_nfev)
                if a.prune > 0 and pr.prune(r.x, a.prune) and pr.blocks:
                    r = pr.solve(a.max_nfev)
                cam_fit = pr.unpack(r.x)
            fields, lfs, cams = cam_fit
            rg = []
            for k in range(win.V):
                t = triangulate(win, cams, lfs, k)
                base = win.rho0_pts[k]
                sc = np.nanmedian(t / base) if np.isfinite(t).sum() > 50 else 1.0
                rg.append(np.where(np.isfinite(t), t, base * sc))
                out.setdefault("tri_cov", []).append(float(np.isfinite(t).mean()))
            res[v] = metrics(win, None, rg, cams, out); res[v]["t"] = time.time() - t0
            continue
        else:
            pr = Problem(win, o, a.sa, a.sd, f_scale=a.huber)
            if len(pr.blocks) == 0:
                fields, lfs, cams = {}, 0.0, win.cams0
                out["fail"] = 1
            else:
                r = pr.solve(a.max_nfev, a.sparse)
                if a.prune > 0:
                    out["pruned"] = pr.prune(r.x, a.prune)
                    if out["pruned"] and pr.blocks:
                        r = pr.solve(a.max_nfev, a.sparse)
                fields, lfs, cams = pr.unpack(r.x)
                rr = pr.residuals(r.x, prior=False)
                out["med_px"] = float(np.median(pr.pair_medians(r.x)))
                out["med_px0"] = float(np.median(pr.pair_medians(pr.x0)))
                out["lfs"] = float(lfs)
                out["gain"] = {int(i): [float(np.min(f[0])), float(np.max(f[0]))] for i, f in fields.items()}
                if o["kind"] == "cam":
                    cam_fit = (fields, lfs, cams)
        rd = [dense_rho(win, fields, lfs, k, o.get("pow", False)) for k in range(win.V)]
        rg = [win.sample(rd[k], win.xy) for k in range(win.V)]
        res[v] = metrics(win, rd, rg, cams, out); res[v]["t"] = time.time() - t0
    return res


def one_window(job):
    sd, variants, a = job
    k = key_of(sd)
    fz = os.path.join(a.model_root, a.model, k + ".npz"); ff = os.path.join(a.flow_dir, k + ".npz")
    if not (os.path.exists(fz) and os.path.exists(ff)):
        return None
    try:
        z = dict(np.load(fz, allow_pickle=True)); fl = dict(np.load(ff))
        win = Window(sd, z, fl, a.n_pts, np.random.default_rng(zlib.crc32(k.encode())), gt_model=a.gt_model,
                     gt_cams_init=a.gt_cams)
        win.f_thr, win.min_inl = a.f_thr, a.min_inl
        res = run_window(win, variants, a)
    except Exception as e:
        print("ERR", k, repr(e), flush=True)
        return None
    return {"seq": sd, "s": float(win.meta["s"]), "src": win.meta["src_scene"], "res": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--model_root", required=True); ap.add_argument("--flow_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="base,cam,loc1,loc3,tri")
    ap.add_argument("--sa", type=float, default=0.2); ap.add_argument("--sd", type=float, default=0.1)
    ap.add_argument("--n_pts", type=int, default=600); ap.add_argument("--max_nfev", type=int, default=60)
    ap.add_argument("--max", type=int, default=0); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--f_thr", type=float, default=2.0, help="pair screening: F-RANSAC threshold px (0: off)")
    ap.add_argument("--min_inl", type=float, default=0.5); ap.add_argument("--huber", type=float, default=1.0)
    ap.add_argument("--prune", type=float, default=3.0, help="drop pairs with median residual > k x median (0: off)")
    ap.add_argument("--gt_model", type=float, default=None, help="diagnostic: GT depth with relief exponent as the model")
    ap.add_argument("--gt_cams", action="store_true", help="diagnostic: with --gt_model, start from the GT cameras")
    ap.add_argument("--sparse", action="store_true", help="grouped finite differences (jac_sparsity) + lsmr")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    seqs = [l.strip() for l in open(a.list) if l.strip()]
    if a.max:
        seqs = seqs[:a.max]
    seqs = seqs[a.shard::a.n_shards]
    variants = a.variants.split(",")
    t0 = time.time()
    jobs = [(sd, variants, a) for sd in seqs]
    if a.procs > 1:
        from multiprocessing import Pool
        with Pool(a.procs) as pool:
            rows = [r for r in pool.imap(one_window, jobs, chunksize=2) if r is not None]
    else:
        rows = [r for r in map(one_window, jobs) if r is not None]
    print(f"  {len(rows)} windows {time.time() - t0:.0f}s", flush=True)
    json.dump(rows, open(a.out, "w"))
    print("[p1_solve] done", len(rows), flush=True)


if __name__ == "__main__":
    main()
