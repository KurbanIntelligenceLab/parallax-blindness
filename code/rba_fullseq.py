"""Full-sequence output of the frozen RBA-select rule (F8), offline from the decision-free fields that
refine_ba.py --decision select --lr_thresh inf --regions 3 saves.

Frozen rule (ops/LOG.md, 23 Oct 03:30): flat iff gate (translation evidence, fit <= 1.5 px) AND LR0 > 5000 AND LR0 >= LR-1
AND every 3x3 region with >= 100 correspondences has a relief gain < 0.3. When it fires, the output is the flat (lam = 0)
hypothesis for the WHOLE sequence; otherwise every output field is the model's, unchanged.
  frame 0   the flat fit's plane: refine_ba.relief_depth with the saved slant (da, db) and focal scale fs, the same call as
            rba_apply.py --rule region, so decision and frame-0 depth are bit-identical to rba_apply.py's;
  plane     in frame-0 camera coordinates n . X = 1 with n = (pc0 fs + da, pc1 fs + db, pc2) (pc = the model's layout plane,
            refine_ba.frame0_grid), seen through the fitted focal f = f0 fs and principal point c;
  cameras   refine_ba saves the flat fit's slant and focal scale but not its cameras, so each camera k is fitted again with
            the plane held fixed: refine_ba.residuals with lam, da, db, fs pinned (Huber, f_scale 1 px) on all textured,
            forward-backward-consistent RAFT correspondences 0 -> k (refine_ba's flow and sampling, no subsample); starts:
            the model's relative camera, the joint re-fit's camera (below), EPnP-RANSAC on the plane points and the four
            decompositions of a RANSAC homography, screened on a seeded 1500-point subsample, the best refined on all points;
  frame k   the plane seen from camera k (x_k = R_k X + t_k): rho_k = n_k . K^-1 x, n_k = R_k n / (1 + (R_k n) . t_k),
            depth 1 / max(rho_k, 1e-6) as in relief_depth; cam2world poses in the model's world (its frame-0 pose kept),
            focal_px = the shared fitted focal for every frame; conf and the other fields stay the model's.
Diagnostics of a switched sequence (JSON field rba_fs_diag): median reprojection error per frame of the output, its Huber
cost per residual on a seeded 1500-point subsample next to the saved flat-fit cost (rba_hyp[2] / rba_hyp[7]), the winning
camera start per frame, and a joint re-fit of the flat hypothesis on that subsample (slant, focal and cameras free: refine_ba.solve
with lam pinned at 0, from refine_ba's zero-slant model-camera start and from the saved slant / focal with the model cameras) whose
slant, focal and cameras are compared with the saved and output ones.
F8b options (defaults keep the F8 output): --horizon nan writes NaN instead of the 1e6 clamp where the plane's inverse depth
is <= 1e-6 (beyond its horizon), in every frame; --twins stores the flat fit's other local minima (twin_candidates: the other
decompositions of each frame's plane homography, refined by the joint flat re-fit, cameras re-fitted on all points), and select
applies a twin cue offline (pick_candidate). The decision and the frozen rule never change.
Modes:
  decide   (CPU) the frozen rule + frame-0 depth hash for every file of --in_dir; writes a JSON with the switched files
  full     (GPU) RAFT and the camera fit for the switched files; writes their full-sequence npz to --out_dir (the unswitched
           ones only with --write_all, as the input plus rba_rule)
  regress  (CPU) runs rba_apply.py itself (its np.savez_compressed captured in memory, nothing written) and compares its
           decision and frame-0 depth bit for bit with decide's; also checks that frames 1.. are untouched
  select   (CPU) offline twin cue on full outputs stored with --twins (--in_dir = decision-free inputs, --full_dir, --cue)
Usage:  rba_fullseq.py decide|regress --in_dir D --out_json J [--shard i --n_shards n]
        rba_fullseq.py full --in_dir D --out_dir O [--files F] [--shard i --n_shards n] [--skip_existing] [--write_all]
                            [--twins] [--horizon clamp|nan]
        rba_fullseq.py select --in_dir D --full_dir F --out_dir O --cue current|model_rot|cost|both [--horizon nan]
"""
import argparse, glob, hashlib, json, os, sys, time, zlib
import numpy as np
from refine_ba import frame0_grid, relief_depth, residuals, solve, data_cost

TAU, LAM_MAX, MIN_PTS = 5000.0, 0.3, 100            # the frozen rule (not a parameter of this module)
RULE_TAG = "region:5000:0.3"                        # rba_apply.py's rba_rule for --rule region --tau 5000 --lam_max 0.3
PRI0 = {"lam_sd": 1, "fs_sd": 1, "w": 0}            # refine_ba's prior-free data residuals
PRI = {"lam_sd": 0.5, "fs_sd": 0.1, "w": 1.0}       # refine_ba's default priors (joint re-fit diagnostic)
N_SUB = 1500                                        # refine_ba's correspondences per frame (diagnostic subsample)


# ----------------------------------------------------------------------------- decision and frame 0 (no GPU)

def decide(z):
    """The frozen rule on the saved fields, with the arithmetic of rba_apply.py --rule region. z: dict of a decision-free npz."""
    if "rba_hyp" not in z:
        return False
    assert float(z["rba_decision"]) == 1.0, "input already carries a decision (run refine_ba with --lr_thresh inf)"
    lr0, lrm = float(z["rba_hyp"][5]), float(z["rba_hyp"][6])
    rg = z["rba_regions"]; ok = rg[:, 1] >= MIN_PTS
    fire = lr0 > TAU and lr0 >= lrm and ok.any() and bool(np.all(rg[ok, 0] < LAM_MAX))
    return bool(int(z["rba_gate"]) and fire)


def flat_frame0(z):
    """Frame-0 depth of the saved flat (lam 0) fit: rba_apply.py's call, so the result is bit-identical."""
    h, da, db, fs = (float(v) for v in z["rba_hyp_params"][1])
    _, _, _, U, V, rho0, pc = frame0_grid(z, 518)
    return relief_depth(rho0, U, V, pc, h, da, db, fs)


def frame0_out(z):
    """(switched, frame-0 output depth): the flat plane when the rule fires, else the model's frame 0."""
    sw = decide(z)
    return sw, (flat_frame0(z) if sw else z["depth_z"][0])


def sha1(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


# ----------------------------------------------------------------------------- geometry

def plane_of(z):
    """The saved flat fit as a plane n . X = 1 in frame-0 camera coordinates, its focal f = f0 fs (grid pixels), principal point c,
    grid (h, w), and the frame0_grid quantities used by the camera fit."""
    D0, f0, c, U, V, rho0, pc = frame0_grid(z)
    _, da, db, fs = (float(v) for v in z["rba_hyp_params"][1])
    n = np.array([pc[0] * fs + da, pc[1] * fs + db, pc[2]], np.float64)
    return dict(n=n, f=f0 * fs, f0=f0, fs=fs, da=da, db=db, c=c, hw=D0.shape, U=U, V=V, rho0=rho0, pc=pc)


def plane_depth(n, R, t, f, c, hw, horizon="clamp"):
    """z-depth of the plane n . X = 1 (frame-0 coordinates) seen from the camera x_k = R X + t, on an h x w grid with focal f
    and principal point c. Returns (depth float32 with 1 / max(rho, 1e-6) as relief_depth, number of pixels whose ray misses
    the plane in front of the camera, d = 1 + (R n) . t (> 0: camera on frame 0's side of the plane)). horizon "nan": the
    pixels beyond the plane's horizon (rho <= 1e-6) are NaN instead of the clamp 1e6."""
    m = R @ n; d = 1.0 + float(m @ t)
    nk = m / d
    h, w = hw
    yy, xx = np.mgrid[0:h, 0:w]
    rho = nk[0] * (xx - c[0]) / f + nk[1] * (yy - c[1]) / f + nk[2]
    D = (1.0 / np.maximum(rho, 1e-6)).astype(np.float32)
    if horizon == "nan":
        D[rho <= 1e-6] = np.nan
    return D, int((rho <= 1e-6).sum()), d


CLAMP_DEPTH = np.float32(1.0 / 1e-6)                # relief_depth's value where the plane's inverse depth is <= 1e-6


def horizon_nan(D0):
    """Frame-0 flat depth with the relief_depth clamp (pixels beyond the plane's horizon) replaced by NaN."""
    D0 = np.array(D0, np.float32, copy=True)
    D0[D0 >= CLAMP_DEPTH] = np.nan
    return D0


def plane_variant(P, da, db, fs):
    """P (plane_of) for another member of the flat family: slant (da, db) and focal scale fs. Every member keeps the family's
    gauge, the inverse depth pc2 on the optical axis."""
    Q = dict(P)
    Q.update(da=float(da), db=float(db), fs=float(fs), f=P["f0"] * float(fs),
             n=np.array([P["pc"][0] * fs + da, P["pc"][1] * fs + db, P["pc"][2]], np.float64))
    return Q


def candidate_output(z, cand, horizon="clamp"):
    """Full-sequence depth and relative cameras of one flat candidate {da, db, fs, cams [nf, 6]} of the decision-free input z:
    frame 0 by relief_depth (the saved candidate gives rba_apply's frame 0 bit for bit), frames k = the plane seen from camera k."""
    import cv2
    P = plane_variant(plane_of(z), cand["da"], cand["db"], cand["fs"])
    D0 = relief_depth(P["rho0"], P["U"], P["V"], P["pc"], 0.0, P["da"], P["db"], P["fs"])
    depths = [horizon_nan(D0) if horizon == "nan" else D0]
    rel = []
    for c in np.asarray(cand["cams"], np.float64):
        R = cv2.Rodrigues(c[:3].reshape(3, 1))[0]; t = c[3:]
        depths.append(plane_depth(P["n"], R, t, P["f"], P["c"], P["hw"], horizon)[0]); rel.append((R, t))
    return np.stack(depths), rel, P


def quat_to_R(q):                                   # refine_mc.quat_to_R (x, y, z, w), copied: refine_mc loads torch
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    """Rotation matrix -> unit quaternion (x, y, z, w), the inverse of quat_to_R (Shepperd's method), w >= 0."""
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0); w = 0.25 * s
        x, y, z = (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w]); q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def model_rel_cams(z):
    """The model's relative cameras frame 0 -> k (x_k = R_k x_0 + t_k) from its cam2world poses, as refine_ba's camera inits."""
    Rm = [quat_to_R(q) for q in z["cam_quats"].astype(np.float64)]
    tw = z["cam_trans"].astype(np.float64)
    return [(Rm[k].T @ Rm[0], Rm[k].T @ (tw[0] - tw[k])) for k in range(1, len(Rm))]


def rel_to_c2w(z, rel):
    """Relative cameras (R_k, t_k), k = 1.., -> cam2world (quats [V,4] x,y,z,w, trans [V,3]) in the model's world: frame 0 keeps
    the model's pose T0 (cam2world R0, t0), camera k = T0 composed with the inverse of x_k = R_k x_0 + t_k."""
    R0 = quat_to_R(z["cam_quats"][0].astype(np.float64)); t0 = z["cam_trans"][0].astype(np.float64)
    qs, ts = [z["cam_quats"][0].astype(np.float64)], [t0]
    for R, t in rel:
        Rc = R0 @ R.T
        qs.append(R_to_quat(Rc)); ts.append(t0 - Rc @ t)
    return np.stack(qs), np.stack(ts)


def rot_angle(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def dir_angle(ta, tb):
    na, nb = np.linalg.norm(ta), np.linalg.norm(tb)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(ta @ tb / na / nb, -1, 1))))


# ----------------------------------------------------------------------------- camera fit with the plane fixed

def frame_data(P, p0, q):
    """refine_ba's data tuple of one frame for correspondences p0 (frame-0 px) -> q (frame-k px)."""
    xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
    u, v = P["U"][yi, xi], P["V"][yi, xi]
    pc = P["pc"]
    return (u, v, P["rho0"][yi, xi], pc[0] * u + pc[1] * v + pc[2], q, P["f0"], P["c"])


def plane_points(P, dk):
    """3D points (frame-0 camera) of the plane at the correspondences of dk, as refine_ba.residuals builds them for lam 0."""
    u, v, rho0p, pip, q, f0, c = dk
    uu, vv = u / P["fs"], v / P["fs"]
    rho = np.maximum(pip + P["da"] * uu + P["db"] * vv, 1e-6)
    return np.stack([uu / rho, vv / rho, 1 / rho], 1)


def camera_starts(P, dk, cam_model, extra=()):
    """Starts (name, [rvec, t]) for one frame's camera with the plane fixed: the model's relative camera, extra ones (the joint
    re-fit's camera), EPnP-RANSAC on the plane points, and the decompositions of a RANSAC homography (the plane n . X = 1 maps
    frame 0 to frame k by K (R + t n^T) K^-1; cv2.decomposeHomographyMat returns t / d with d = 1 / |n|)."""
    import cv2
    xs = [("model", np.asarray(cam_model, np.float64))] + [(nm, np.asarray(x, np.float64)) for nm, x in extra]
    X, q = plane_points(P, dk), dk[4]
    if len(X) < 30:
        return xs
    K = np.array([[P["f"], 0, P["c"][0]], [0, P["f"], P["c"][1]], [0, 0, 1.0]])
    try:
        good, rv, tv, inl = cv2.solvePnPRansac(X, q, K, None, iterationsCount=500, reprojectionError=2.0, flags=cv2.SOLVEPNP_EPNP)
        if good:
            xs.append(("epnp", np.r_[rv.ravel(), tv.ravel()]))
    except cv2.error:
        pass
    p0 = np.c_[dk[0] * dk[5] + dk[6][0], dk[1] * dk[5] + dk[6][1]]          # frame-0 pixels (u = (x - cx) / f0)
    try:
        H, _ = cv2.findHomography(p0, q, cv2.RANSAC, 2.0)
        if H is not None:
            _, Rs, ts, _ = cv2.decomposeHomographyMat(H, K)
            d = 1.0 / np.linalg.norm(P["n"])
            xs += [(f"homography{j}", np.r_[cv2.Rodrigues(R)[0].ravel(), t.ravel() * d]) for j, (R, t) in enumerate(zip(Rs, ts))]
    except cv2.error:
        pass
    return xs


def fit_camera(P, dk, dsub, starts):
    """Camera of one frame with the flat plane, slant and focal fixed: refine_ba.residuals (lam 0, da, db, log fs pinned) with
    Huber loss f_scale 1 px. Every start is screened on the 1500-point subsample dsub (100 evaluations), the best one is refined
    on all correspondences dk (200). Returns (cam [6], robust cost on dk, median px error on dk, name of the winning start)."""
    from scipy.optimize import least_squares
    base = np.r_[0.0, P["da"], P["db"], np.log(P["fs"])]
    fun = lambda cam, d: residuals(np.r_[base, cam], [d], 1, PRI0)[:-2]
    best, name = None, None
    for nm, x0 in starts:
        try:
            r = least_squares(fun, x0, args=(dsub,), loss="huber", f_scale=1.0, method="trf", x_scale="jac", max_nfev=100)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best, name = r, nm
    if best is None:
        return None, float("nan"), float("nan"), None
    try:
        r = least_squares(fun, best.x, args=(dk,), loss="huber", f_scale=1.0, method="trf", x_scale="jac", max_nfev=200)
    except Exception:
        return None, float("nan"), float("nan"), None
    e = fun(r.x, dk); n = len(e) // 2
    return r.x, float(r.cost), float(np.median(np.hypot(e[:n], e[n:]))), name


def homography_solutions(P, R, t):
    """The physically valid decompositions of the homography H = K (R + t n^T) K^-1 of the plane P["n"] and camera (R, t)
    (cv2.decomposeHomographyMat: R_i, t_i / d, unit n_i), as (n', R', t') in the family's gauge n'_z = n_z (the plane's inverse
    depth on the optical axis; n' = n_i / d with d = n_i,z / n_z, t' = t_i d); the input solution is among them."""
    import cv2
    K = np.array([[P["f"], 0, P["c"][0]], [0, P["f"], P["c"][1]], [0, 0, 1.0]])
    try:
        _, Rs, ts, ns = cv2.decomposeHomographyMat(K @ (R + np.outer(t, P["n"])) @ np.linalg.inv(K), K)
    except cv2.error:
        return []
    nz, out = float(P["n"][2]), []
    for Ri, ti, ni in zip(Rs, ts, ns):
        ni, ti = ni.ravel(), ti.ravel()
        if ni[2] * nz <= 1e-12:                                  # plane behind the camera on the optical axis
            continue
        d = ni[2] / nz
        out.append((ni / d, Ri, ti * d))
    return out


def frame0_rel_diff(P, a, b):
    """Median relative difference of the frame-0 depth of two flat candidates a, b ({da, db, fs}) over the central 80 %."""
    Da = relief_depth(P["rho0"], P["U"], P["V"], P["pc"], 0.0, a["da"], a["db"], a["fs"]).astype(np.float64)
    Db = relief_depth(P["rho0"], P["U"], P["V"], P["pc"], 0.0, b["da"], b["db"], b["fs"]).astype(np.float64)
    h, w = Da.shape
    m = np.zeros((h, w), bool); m[int(.1 * h):int(.9 * h), int(.1 * w):int(.9 * w)] = True
    m &= (Da < CLAMP_DEPTH) & (Db < CLAMP_DEPTH)
    return float(np.median(np.abs(Da[m] / Db[m] - 1))) if m.sum() >= 100 else float("inf")


def twin_candidates(P, cur, dks, subs, cam_ms, rel_m, npts, min_diff=0.01):
    """Other local minima of the flat fit, reached from the twin decompositions of the current output (F8b). cur = candidate 0
    {da, db, fs, cams, cost, ...}. Seeds: for every frame k, each valid decomposition of its homography other than the current
    one (plane n' in the gauge, camera k); the other frames start from the best (robust cost on the subsample, seed plane
    fixed) of their current camera and their own decompositions. Each seed is refined by the joint flat re-fit (refine_ba.solve,
    lam pinned at 0, slant / focal / cameras free, refine_ba's priors) on the seeded 1500-point subsample; a result whose frame-0
    depth is within min_diff (median relative) of a kept candidate is dropped; each kept one gets its cameras re-fitted on all
    points with its plane fixed (fit_camera), so its robust cost is comparable with candidate 0's."""
    import cv2
    nf = len(dks)
    base = lambda Q: np.r_[0.0, Q["da"], Q["db"], np.log(Q["fs"])]
    huber = lambda r: 0.5 * float(np.sum(np.where(r * r <= 1, r * r, 2 * np.abs(r) - 1)))
    cams_cur = np.asarray(cur["cams"], np.float64)
    Rcur = [cv2.Rodrigues(c[:3].reshape(3, 1))[0] for c in cams_cur]
    sols = [homography_solutions(P, Rcur[k], cams_cur[k, 3:]) for k in range(nf)]
    seeds = []
    for k in range(nf):
        if len(sols[k]) < 2:
            continue
        dself = [rot_angle(Ri, Rcur[k]) + np.degrees(np.linalg.norm(ni / np.linalg.norm(ni) - P["n"] / np.linalg.norm(P["n"])))
                 for ni, Ri, ti in sols[k]]
        i0 = int(np.argmin(dself))
        seeds += [(k, ni, Ri, ti) for i, (ni, Ri, ti) in enumerate(sols[k]) if i != i0]
    kept, info = [cur], {"n_seeds": len(seeds), "seed_results": []}
    for k, ni, Ri, ti in seeds:
        Q = plane_variant(P, ni[0] - P["pc"][0] * P["fs"], ni[1] - P["pc"][1] * P["fs"], P["fs"])
        start = []
        for j in range(nf):
            if j == k:
                start.append(np.r_[cv2.Rodrigues(Ri)[0].ravel(), ti]); continue
            opts = [cams_cur[j]] + [np.r_[cv2.Rodrigues(Rj)[0].ravel(), tj] for _, Rj, tj in sols[j]]
            costs = [huber(residuals(np.r_[base(Q), o], [subs[j]], 1, PRI0)[:-2]) for o in opts]
            start.append(opts[int(np.argmin(costs))])
        try:
            x = solve(subs, nf, np.r_[base(Q), np.concatenate(start)], PRI, max_nfev=100, lam_fix=0.0).x
        except Exception:
            info["seed_results"].append({"k": k + 1, "status": "fit_failed"}); continue
        c = {"da": float(x[1]), "db": float(x[2]), "fs": float(np.exp(x[3])), "refit_cams": x[4:].reshape(nf, 6)}
        diffs = [frame0_rel_diff(P, c, o) for o in kept]
        info["seed_results"].append({"k": k + 1, "status": "kept" if min(diffs) > min_diff else "duplicate",
                                     "min_diff": float(min(diffs))})
        if min(diffs) <= min_diff:
            continue
        Q = plane_variant(P, c["da"], c["db"], c["fs"])
        cams, cost, med = [], [], []
        for j in range(nf):
            cam = None
            if npts[j] >= 30:
                cam, cj, mj, _ = fit_camera(Q, dks[j], subs[j], camera_starts(Q, dks[j], cam_ms[j], [("refit", c["refit_cams"][j])]))
            if cam is None:
                cam, cj, mj = c["refit_cams"][j], float("nan"), float("nan")
            cams.append(cam); cost.append(cj); med.append(mj)
        c.update(name=f"twin{len(kept)}", seed_frame=k + 1, cams=np.stack(cams), cost_frames=cost, med_px=med)
        kept.append(c)
    for c in kept:
        Rc = [cv2.Rodrigues(cc[:3].reshape(3, 1))[0] for cc in np.asarray(c["cams"], np.float64)]
        c["rot_vs_model"] = [rot_angle(Rc[j], rel_m[j][0]) for j in range(nf)]
        c["cost_total"] = float(np.nansum(c["cost_frames"]))
    return kept, info


def full_sequence(z, flow, key, refit=True, twins=False, horizon="clamp"):
    """Full-sequence flat output of one switched sequence (see the module docstring). Returns (output dict, diagnostics)."""
    import cv2
    from refine_mc import load_frames
    from refine_ra import textured_sample
    P = plane_of(z)
    h, w = P["hw"]
    ims = load_frames(str(z["seq_dir"]), 518, hw=(h, w))
    nf = len(ims) - 1
    rel_m = model_rel_cams(z)
    cam_ms = [np.r_[cv2.Rodrigues(Rm)[0].ravel(), tm] for Rm, tm in rel_m]
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    dks, subs, npts = [], [], []
    for k in range(1, nf + 1):                                   # refine_ba's flow and textured sampling, frame 0 -> k
        fl, ok = flow(ims[0], ims[k]); fl_np, ok_np = fl.cpu().numpy(), ok.cpu().numpy()
        p0 = textured_sample(ims[0], ok_np)
        q = p0 + fl_np[p0[:, 1].astype(int), p0[:, 0].astype(int)].astype(np.float64)
        sel = rng.choice(len(p0), N_SUB, replace=False) if len(p0) > N_SUB else np.arange(len(p0))
        dks.append(frame_data(P, p0, q)); subs.append(frame_data(P, p0[sel], q[sel])); npts.append(int(len(p0)))
    lfs = np.log(P["fs"])
    n_res = 2 * sum(len(d[4]) for d in subs)
    diag = {"key": key, "frames": []}
    # joint re-fit of the flat hypothesis on the subsample (refine_ba.solve, lam pinned at 0; refine_ba's zero-slant model-camera
    # start, and the saved slant / focal with the model cameras): a diagnostic, and one more camera start
    jc = None
    if refit:
        fits = []
        for x0 in (np.r_[0.0, 0.0, 0.0, 0.0, np.concatenate(cam_ms)], np.r_[0.0, P["da"], P["db"], lfs, np.concatenate(cam_ms)]):
            try:
                fits.append(solve(subs, nf, x0, PRI, max_nfev=100, lam_fix=0.0).x)
            except Exception:
                pass
        if fits:
            cc = [data_cost(x, subs, nf)[0] for x in fits]
            x = fits[int(np.argmin(cc))]
            jc = x[4:].reshape(nf, 6)
            diag["refit"] = {"cost_per_res": float(min(cc)) / max(n_res, 1), "da": float(x[1]), "db": float(x[2]),
                             "fs": float(np.exp(x[3])), "saved": [P["da"], P["db"], P["fs"]]}
    cams, depths = [], [flat_frame0(z) if horizon == "clamp" else horizon_nan(flat_frame0(z))]
    costs, meds = [], []
    for k in range(nf):
        Rm, tm = rel_m[k]
        fr = {"k": k + 1, "n_pts": npts[k]}
        cam, cost, med = None, float("nan"), float("nan")
        if npts[k] >= 30:
            starts = camera_starts(P, dks[k], cam_ms[k], [("refit", jc[k])] if jc is not None else [])
            cam, cost, med, nm = fit_camera(P, dks[k], subs[k], starts)
            fr.update(cost_per_res=cost / max(2 * npts[k], 1), med_px=med, fit="plane_fixed", start=nm, n_starts=len(starts))
        if cam is None:                                          # too few correspondences or no fit: the model's camera for this frame
            cam, fr["fit"] = cam_ms[k], "model_kept"
        R = cv2.Rodrigues(cam[:3].reshape(3, 1))[0]; t = cam[3:]
        D, n_miss, dd = plane_depth(P["n"], R, t, P["f"], P["c"], (h, w), horizon)
        fr.update(n_miss=n_miss, side=dd, rot_vs_model_deg=rot_angle(R, Rm), tdir_vs_model_deg=dir_angle(t, tm))
        cams.append(cam); depths.append(D); diag["frames"].append(fr); costs.append(cost); meds.append(med)
    cams = np.stack(cams)
    tw = None
    if twins:                                                    # F8b: other local minima of the flat fit (twin decompositions)
        cur = {"name": "current", "da": P["da"], "db": P["db"], "fs": P["fs"], "cams": cams, "cost_frames": costs, "med_px": meds}
        kept, tinfo = twin_candidates(P, cur, dks, subs, cam_ms, rel_m, npts)
        js = lambda v: v.tolist() if isinstance(v, np.ndarray) else v
        tw = {"candidates": [{k: js(v) for k, v in c.items() if k != "refit_cams"} for c in kept], **tinfo}
    p_out = np.r_[0.0, P["da"], P["db"], lfs, cams.ravel()]
    diag["out_cost_per_res_sub"] = data_cost(p_out, subs, nf)[0] / max(n_res, 1)
    diag["saved_cost_per_res"] = float(z["rba_hyp"][2]) / max(float(z["rba_hyp"][7]), 1.0)
    if "refit" in diag:
        diag["refit"]["rot_vs_out_deg"] = [rot_angle(cv2.Rodrigues(jc[k, :3].reshape(3, 1))[0], cv2.Rodrigues(cams[k, :3].reshape(3, 1))[0]) for k in range(nf)]
        diag["refit"]["tdir_vs_out_deg"] = [dir_angle(jc[k, 3:], cams[k, 3:]) for k in range(nf)]
    rel = [(cv2.Rodrigues(c[:3].reshape(3, 1))[0], c[3:]) for c in cams]
    cq, ct = rel_to_c2w(z, rel)
    wm = float(z["res_hw"][1]) if "res_hw" in z else float(z["res"])
    out = dict(z)
    out["depth_z"] = np.stack(depths).astype(z["depth_z"].dtype)
    out["cam_quats"] = cq.astype(z["cam_quats"].dtype); out["cam_trans"] = ct.astype(z["cam_trans"].dtype)
    out["focal_px"] = np.full(len(ims), P["f"] * wm / w, dtype=np.asarray(z["focal_px"]).dtype)
    out["ra_flag"] = np.int8(1); out["rba_decision"] = np.float32(0.0); out["rba_rule"] = RULE_TAG
    out["rba_fullseq"] = np.int8(1); out["rba_cams_rel"] = cams.astype(np.float64)
    out["rba_plane_n"] = P["n"]; out["rba_focal_grid_px"] = np.float64(P["f"])
    out["rba_fs_diag"] = json.dumps(diag)
    if horizon != "clamp":
        out["rba_horizon"] = horizon
    if tw is not None:
        out["rba_twins"] = json.dumps(tw)
    return out, diag


def current_candidate(z, zo):
    """Candidate 0 of an F8 output written without --twins: the saved flat fit and the output cameras; rot_vs_model and
    cost_total as far as they can be rebuilt without the flow (cost NaN)."""
    import cv2
    _, da, db, fs = (float(v) for v in z["rba_hyp_params"][1])
    cams = np.asarray(zo["rba_cams_rel"], np.float64)
    rel_m = model_rel_cams(z)
    return {"name": "current", "da": da, "db": db, "fs": fs, "cams": cams.tolist(), "cost_total": float("nan"),
            "rot_vs_model": [rot_angle(cv2.Rodrigues(c[:3].reshape(3, 1))[0], rel_m[j][0]) for j, c in enumerate(cams)]}


def pick_candidate(cands, cue):
    """Index of the flat candidate a twin cue selects (F8b): "current" keeps candidate 0; "model_rot" = the smallest mean rotation
    angle to the model's own relative rotations; "cost" = the smallest total robust reprojection cost (cameras re-fitted with each
    plane fixed, all points); "both" = an alternative only when model_rot and cost pick the same one."""
    if cue == "current" or len(cands) < 2:
        return 0
    a = int(np.argmin([np.nanmean(c["rot_vs_model"]) for c in cands]))
    b = int(np.argmin([c["cost_total"] for c in cands]))
    return {"model_rot": a, "cost": b, "both": a if a == b else 0}[cue]


# ----------------------------------------------------------------------------- modes

def file_list(a):
    if getattr(a, "files", None):
        names = [l.strip() for l in open(a.files) if l.strip()]
        fl = [n if os.path.isabs(n) else os.path.join(a.in_dir, n) for n in names]
    else:
        fl = sorted(glob.glob(os.path.join(a.in_dir, "*.npz")))
    return fl[a.shard::a.n_shards]


def run_decide(a, files=None):
    rows = {}
    for f in files or file_list(a):
        z = dict(np.load(f, allow_pickle=True))
        sw, d0 = frame0_out(z)
        rows[os.path.basename(f)] = {"switch": sw, "h0": sha1(d0), "hrest": sha1(z["depth_z"][1:])}
    return rows


def run_regress(a):
    import rba_apply
    assert not getattr(a, "files", None), "regress runs on the whole --in_dir (rba_apply's own file order)"
    files = file_list(a)
    cap, real = {}, np.savez_compressed

    def capture(path, **kw):                                # rba_apply's output, kept in memory instead of written
        cap[os.path.basename(path)] = {"ra_flag": int(kw["ra_flag"]) if "ra_flag" in kw else None,
                                       "dec": float(kw["rba_decision"]) if "rba_decision" in kw else None,
                                       "h0": sha1(np.asarray(kw["depth_z"])[0]), "hrest": sha1(np.asarray(kw["depth_z"])[1:]),
                                       "rule": str(kw.get("rba_rule"))}
    tmp = os.path.join(os.path.dirname(os.path.abspath(a.out_json)), "rba_apply_unused_out")
    argv = sys.argv
    sys.argv = ["rba_apply.py", "--in_dir", a.in_dir, "--out_dir", tmp, "--rule", "region", "--tau", "5000", "--lam_max", "0.3",
                "--shard", str(a.shard), "--n_shards", str(a.n_shards)]
    np.savez_compressed = capture
    try:
        rba_apply.main()
    finally:
        np.savez_compressed = real; sys.argv = argv
    mine = run_decide(a, files)
    res = {"in_dir": a.in_dir, "shard": a.shard, "n_shards": a.n_shards, "n_files": len(files), "n_captured": len(cap),
           "n_switch_mine": 0, "n_switch_apply": 0, "mismatch_decision": [], "mismatch_frame0": [], "mismatch_rest": [],
           "missing": [], "switched": []}
    for f in files:
        b = os.path.basename(f); m = mine[b]; r = cap.get(b)
        if r is None:
            res["missing"].append(b); continue
        sw_apply = r["ra_flag"] == 1
        res["n_switch_mine"] += int(m["switch"]); res["n_switch_apply"] += int(sw_apply)
        if m["switch"]:
            res["switched"].append(b)
        if m["switch"] != sw_apply or (r["dec"] is not None and r["dec"] != (0.0 if m["switch"] else 1.0)):
            res["mismatch_decision"].append(b)
        if m["h0"] != r["h0"]:
            res["mismatch_frame0"].append(b)
        if m["hrest"] != r["hrest"]:
            res["mismatch_rest"].append(b)
    res["ok"] = not (res["mismatch_decision"] or res["mismatch_frame0"] or res["mismatch_rest"] or res["missing"])
    return res


def run_full(a):
    import torch
    from refine_mc import Flow
    os.makedirs(a.out_dir, exist_ok=True)
    files = file_list(a)
    flow = Flow("cuda")
    print(f"[rba_fullseq] full n_files={len(files)} gpu={torch.cuda.get_device_name(0)} out={a.out_dir}", flush=True)
    n_sw = 0
    for i, f in enumerate(files):
        b = os.path.basename(f); of = os.path.join(a.out_dir, b)
        if a.skip_existing and os.path.exists(of):
            continue
        z = dict(np.load(f, allow_pickle=True))
        if not decide(z):
            if a.write_all:
                z["rba_rule"] = RULE_TAG; z["rba_fullseq"] = np.int8(0)
                np.savez_compressed(of, **z)
            continue
        t0 = time.time()
        out, diag = full_sequence(z, flow, b[:-4], refit=not a.no_refit, twins=a.twins, horizon=a.horizon)
        out["rba_fullseq_runtime_s"] = np.float32(time.time() - t0)
        np.savez_compressed(of, **out); n_sw += 1
        if n_sw % a.log_every == 1:
            fr = diag["frames"]
            print(f"  {i}/{len(files)} {b[-60:]} med_px={[round(x.get('med_px', -1), 2) for x in fr]} "
                  f"cost/res out {diag['out_cost_per_res_sub']:.3f} saved {diag['saved_cost_per_res']:.3f} "
                  f"refit {diag.get('refit', {}).get('cost_per_res', float('nan')):.3f} {time.time() - t0:.1f}s", flush=True)
    print(f"[rba_fullseq] done switched_written={n_sw}", flush=True)


def run_select(a):
    """Offline twin selection (F8b): for every switched sequence with stored candidates (full --twins), the candidate the cue
    picks is written as the full-sequence output (depth of every frame, cameras, focal), with the horizon option; the
    decision-free input (--in_dir) supplies the model's frame 0 for the flat family."""
    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.full_dir, "*.npz")))[a.shard::a.n_shards]
    n = {"written": 0, "switched_to_twin": 0}
    for fo in files:
        b = os.path.basename(fo); of = os.path.join(a.out_dir, b)
        if a.skip_existing and os.path.exists(of):
            continue
        zo = dict(np.load(fo, allow_pickle=True))
        if int(zo.get("rba_fullseq", 0)) != 1:
            continue
        z = dict(np.load(os.path.join(a.in_dir, b), allow_pickle=True))
        tw = json.loads(str(zo["rba_twins"])) if "rba_twins" in zo else {"candidates": [current_candidate(z, zo)]}
        i = pick_candidate(tw["candidates"], a.cue)
        cand = tw["candidates"][i]
        D, rel, P = candidate_output(z, cand, a.horizon)
        cq, ct = rel_to_c2w(z, rel)
        wm = float(z["res_hw"][1]) if "res_hw" in z else float(z["res"])
        zo["depth_z"] = D.astype(z["depth_z"].dtype)
        zo["cam_quats"] = cq.astype(z["cam_quats"].dtype); zo["cam_trans"] = ct.astype(z["cam_trans"].dtype)
        zo["focal_px"] = np.full(len(D), P["f"] * wm / P["hw"][1], dtype=np.asarray(z["focal_px"]).dtype)
        zo["rba_cams_rel"] = np.asarray(cand["cams"], np.float64); zo["rba_plane_n"] = P["n"]
        zo["rba_focal_grid_px"] = np.float64(P["f"]); zo["rba_twin_pick"] = np.int8(i); zo["rba_twin_cue"] = a.cue
        zo["rba_horizon"] = a.horizon
        np.savez_compressed(of, **zo); n["written"] += 1; n["switched_to_twin"] += int(i != 0)
    print(f"[rba_fullseq] select cue={a.cue} horizon={a.horizon} {n}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["decide", "full", "regress", "select"])
    ap.add_argument("--in_dir", required=True); ap.add_argument("--out_dir", default=None); ap.add_argument("--out_json", default=None)
    ap.add_argument("--files", default=None, help="text file of npz names (or paths) inside --in_dir to process (decide, full)")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true"); ap.add_argument("--write_all", action="store_true")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--no_refit", action="store_true", help="full: skip the joint re-fit diagnostic")
    ap.add_argument("--twins", action="store_true", help="full: also store the twin candidates of the flat fit (F8b)")
    ap.add_argument("--horizon", choices=["clamp", "nan"], default="clamp",
                    help="pixels beyond the plane's horizon: clamp = relief_depth's 1e6 (rba_apply's frame 0), nan = invalid")
    ap.add_argument("--full_dir", default=None, help="select: full-sequence outputs with stored twin candidates")
    ap.add_argument("--cue", choices=["current", "model_rot", "cost", "both"], default="current", help="select: twin cue")
    a = ap.parse_args()
    if a.mode in ("full", "select"):
        assert a.out_dir, f"{a.mode} needs --out_dir"
        (run_full if a.mode == "full" else run_select)(a)
        return
    assert a.out_json, f"{a.mode} needs --out_json"
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    t0 = time.time()
    if a.mode == "decide":
        rows = run_decide(a)
        res = {"in_dir": a.in_dir, "shard": a.shard, "n_shards": a.n_shards, "n_files": len(rows),
               "switched": sorted(b for b, r in rows.items() if r["switch"]), "rows": rows}
    else:
        res = run_regress(a)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(a.out_json, "w"))
    print(f"[rba_fullseq] {a.mode} {a.in_dir} shard {a.shard}/{a.n_shards}: files {res['n_files']} switched "
          f"{len(res['switched'])}" + (f" apply {res['n_switch_apply']} ok={res['ok']} mismatches decision/frame0/rest "
          f"{len(res['mismatch_decision'])}/{len(res['mismatch_frame0'])}/{len(res['mismatch_rest'])} missing {len(res['missing'])}"
          if a.mode == "regress" else "") + f" {res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
