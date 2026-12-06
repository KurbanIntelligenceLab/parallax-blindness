"""RBA-select with oracle cameras (S7): is flatness certifiable at small s when the rotation (a gyroscope) or the whole
camera is known?

Same evidence, hypotheses and decision as refine_ba.py (RAFT 0 -> k correspondences, textured and forward-backward
checked, 1500 per frame; frame-0 relief family rho = (1 - lam)(layout plane + slant) + lam rho0; a free-lam fit from
lam in {1, 0, -1}; fixed-lam fits for lam = 1, 0, -1; 3x3 region gains; Huber 1 px; LR_h = 2 (C_1 - C_h) / sigma^2),
with the camera parameters constrained. Variants, all on the same points:
  ref     refine_ba.py as is (6-DoF cameras and focal free): the paired reference;
  rot<d>  rotations fixed to the twin's GT rotations times a gyro error exp([e_k]x), e_k ~ N(0, d^2) deg per axis,
          independent per frame (one unit draw per twin pair, scaled by d, so the levels are paired); translations and
          focal free (the gyro reading taken as exact);
  rotb<d> the same gyro reading as a bounded constraint instead: rotation k = exp([w_k]x) Rg_k with every component of
          w_k within +-3d (the gyro's 3-sigma box); translations and focal free;
  cam     rotations and translation directions fixed to GT (meta.json, frame 0 = identity), one free scale for all
          translations (the model depth fixes the gauge); focal free.
Gate. ref: refine_ba's gate (the best pure rotation with a free focal misfits some frame by > 0.8 px and by > 0.3 px more
than the joint fit, and the joint fit's median error is <= 1.5 px). With a known rotation, the null "no translation" is
that rotation itself with t = 0 (continuous focal), so the oracle gate is open iff some frame's known-rotation misfit
exceeds 0.8 px and the oracle fit's error by 0.3 px, and the oracle fit's median error is <= 1.5 px. For rotb the null
is the best pure rotation inside the gyro's 3-sigma box, same thresholds. Oracle variants let the focal scale range over
[0.5, 2.25] x the model focal (ref keeps refine_ba's [0.8, 1.25]): with the rotation fixed, a focal outside the range
leaves a misfit that reads as translation (on the OOD s = 0 items VGGT's focal is off by > 25 % for 16-31 %).
Decision: the frozen rule (ops/LOG.md, 23 Oct 03:30): gate, LR0 > 5000, LR0 >= LR-1, and lam_k < 0.3 in every region
with >= 100 points; otherwise the model depth is kept.
Subcommands: select (twin-pair subsets), corr (GPU: flow and correspondences per sequence -> npz), fit (CPU: every
variant per sequence -> one JSON line), fitgyro (S7b: real ETH3D gyro rotations from gyro_eth.py, exact and +-3 sd box),
eval (P(3D) per s and variant with scene-cluster bootstrap CIs, paired vs ref).
"""
import argparse, glob, json, os, sys, time, zlib
import numpy as np
import cv2
from scipy.optimize import least_squares
from refine_ba import frame0_grid, residuals, residuals_regions, data_cost, per_frame_err
from refine_ra import textured_sample, rotation_free_focal
from refine_mc import quat_to_R, pose_error

S = "<scratch_root>"; R = "<project_root>"
PRI = {"lam_sd": 0.5, "fs_sd": 0.1, "w": 1.0}                    # refine_ba defaults
ROT_ABS, ROT_MARGIN, FIT_MAX, LR_T, LAM_MAX, MIN_REG, HYP_NFEV, G = 0.8, 0.3, 1.5, 5000.0, 0.3, 100, 100, 3
FS_REF = (0.8, 1.25)                                               # refine_ba's focal-scale bounds (ref)
FS_ORACLE = (0.5, 2.25)                                            # oracle variants: contains f_gt / f0 on the OOD sets
GYRO_DEG = (0.0, 0.05, 0.2)


# ----------------------------------------------------------------------------- constrained relief fits

class Cams:
    """Camera parametrisation of a variant. Full refine_ba layout: [lam(s), da, db, log fs, nf x (rotvec, t)].
    rotb (gyro box): rotation k = exp([w_k]x) Rg_k with each component of w_k in [-3 sd, 3 sd] (sd in rad)."""
    def __init__(self, mode, nf, rv=None, tgt=None, Rg=None, sd=None):
        self.mode, self.nf, self.rv, self.tgt, self.Rg, self.sd = mode, nf, rv, tgt, Rg, sd
        self.n = {"ref": 6 * nf, "rot": 3 * nf, "cam": 1, "rotb": 6 * nf}[mode]
        self.lo, self.hi = -np.inf * np.ones(self.n), np.inf * np.ones(self.n)
        if mode == "rotb":
            self.lo[:3 * nf], self.hi[:3 * nf] = -3 * sd, 3 * sd

    def full(self, p, n_lam=1):
        if self.mode == "ref":
            return p
        x = p[n_lam + 3:]
        rv = self.rv
        if self.mode == "rotb":
            w, t = x[:3 * self.nf].reshape(self.nf, 3), x[3 * self.nf:].reshape(self.nf, 3)
            rv = np.array([cv2.Rodrigues(cv2.Rodrigues(w[k].reshape(3, 1))[0] @ self.Rg[k])[0].ravel() for k in range(self.nf)])
        else:
            t = x.reshape(self.nf, 3) if self.mode == "rot" else np.exp(x[0]) * self.tgt
        return np.r_[p[:n_lam + 3], np.c_[rv, t].ravel()]

    def cams(self, p, n_lam=1):
        return self.full(p, n_lam)[n_lam + 3:].reshape(self.nf, 6)


def _res(p, C, data, nf, pri):
    return residuals(C.full(p), data, nf, pri)


def _res_reg(p, C, data, rids, nf, K, pri):
    return residuals_regions(C.full(p, K), data, rids, nf, K, pri)


def solve_c(C, data, nf, x0, max_nfev=200, lam_fix=None):
    """refine_ba.solve with the variant's camera parameters (identical to it for mode ref)."""
    fl = np.log(FS_REF if C.mode == "ref" else FS_ORACLE)
    lo = np.r_[-2.0, -np.inf, -np.inf, fl[0], C.lo]
    hi = np.r_[3.0, np.inf, np.inf, fl[1], C.hi]
    if lam_fix is not None:
        lo[0], hi[0] = lam_fix - 1e-7, lam_fix + 1e-7
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    return least_squares(_res, x0, args=(C, data, nf, PRI), loss="huber", f_scale=1.0, method="trf",
                         max_nfev=max_nfev, x_scale="jac", bounds=(lo, hi))


def rot_null(p0, p1, f0, c, R, box=None):
    """Median px misfit of the best no-translation explanation x1 = K_f exp([w]x) R K_f^-1 x0 under a known rotation R:
    w = 0 (box None) or every component of w within +-box (rad); the focal is continuous in the oracle range (Huber 1 px
    data term, several focal starts). A fixed rotation cannot absorb a focal error the way a free rotation does, so the
    focal range must contain the true focal (VGGT's focal is off by > 25 % on 16-31 % of the OOD s = 0 items)."""
    P = np.c_[p0, np.ones(len(p0))]

    def proj(w, lfs):
        f = f0 * np.exp(lfs)
        K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
        Rw = R if w is None else cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0] @ R
        q = (K @ Rw @ np.linalg.inv(K) @ P.T).T
        return q[:, :2] / q[:, 2:3]

    lf = np.log(FS_ORACLE)
    best = np.inf
    for l0 in np.log([0.6, 0.85, 1.2, 1.7]):
        if box is None:
            x = least_squares(lambda x: (proj(None, x[0]) - p1).ravel(), [l0], loss="huber", f_scale=1.0, method="trf",
                              bounds=([lf[0]], [lf[1]]), max_nfev=50).x
            e = proj(None, x[0])
        else:
            x = least_squares(lambda x: (proj(x[:3], x[3]) - p1).ravel(), [0, 0, 0, l0], loss="huber", f_scale=1.0,
                              method="trf", bounds=([-box] * 3 + [lf[0]], [box] * 3 + [lf[1]]), max_nfev=50).x
            e = proj(x[:3], x[3])
        best = min(best, float(np.median(np.linalg.norm(e - p1, axis=1))))
    return best


def run_variant(C, data, rids, nf, e_null, cam0, gt=None):
    """Free fit, gate, lam = 1 / 0 / -1 fits, LR, region gains and the frozen rule, as in refine_ba.main (select).
    e_null: per-frame misfit of the no-translation null; cam0: initial camera parameters; gt: [(R, t)] for pose errors."""
    best = None
    for lam0 in (1.0, 0.0, -1.0):
        try:
            r = solve_c(C, data, nf, np.r_[lam0, 0, 0, 0, cam0])
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return {"ok": False}
    errs = per_frame_err(C.full(best.x), data, nf)
    evid = [bool(en > ROT_ABS and en > e + ROT_MARGIN) for en, e in zip(e_null, errs)]
    fit_ok = float(np.median(errs)) <= FIT_MAX
    gate = bool(any(evid) and fit_ok)
    hyp = {}
    for h in (1.0, 0.0, -1.0):
        fits = []
        for x0 in (np.r_[h, best.x[1:]], np.r_[h, 0, 0, 0, cam0]):
            try:
                fits.append(solve_c(C, data, nf, x0, max_nfev=HYP_NFEV, lam_fix=h).x)
            except Exception:
                pass
        fits = fits or [np.r_[h, best.x[1:]]]
        costs = [data_cost(C.full(x), data, nf) for x in fits]
        j = int(np.argmin([cc[0] for cc in costs]))
        hyp[h] = (fits[j], costs[j][0], costs[j][1])
    rmin = min(hyp.values(), key=lambda t: t[1])[2]
    sig = max(1.4826 * float(np.median(np.abs(rmin))), 0.1)
    lr = {h: 2 * (hyp[1.0][1] - hyp[h][1]) / sig ** 2 for h in (0.0, -1.0)}
    K = G * G
    cnt = np.bincount(np.concatenate(rids), minlength=K)
    fl = np.log(FS_REF if C.mode == "ref" else FS_ORACLE)
    lo = np.r_[np.full(K, -2.0), -np.inf, -np.inf, fl[0], C.lo]
    hi = np.r_[np.full(K, 3.0), np.inf, np.inf, fl[1], C.hi]
    x0 = np.clip(np.r_[np.full(K, best.x[0]), best.x[1:]], lo + 1e-9, hi - 1e-9)
    try:
        rk = least_squares(_res_reg, x0, args=(C, data, rids, nf, K, PRI), loss="huber", f_scale=1.0, method="trf",
                           max_nfev=HYP_NFEV, x_scale="jac", bounds=(lo, hi))
        lamk = rk.x[:K]
    except Exception:
        lamk = np.full(K, np.nan)
    ok = cnt >= MIN_REG
    rmax = float(np.max(lamk[ok])) if ok.any() else float("nan")
    switch = bool(gate and lr[0.0] > LR_T and lr[0.0] >= lr[-1.0] and rmax == rmax and rmax < LAM_MAX)
    out = {"ok": True, "lam": float(best.x[0]), "fs": float(np.exp(best.x[3])), "errs": [float(e) for e in errs],
           "e_null": [float(e) for e in e_null], "evid": evid, "fit_ok": bool(fit_ok), "gate": gate,
           "cost": [float(hyp[h][1]) for h in (1.0, 0.0, -1.0)], "sig": sig, "lr0": float(lr[0.0]), "lrm": float(lr[-1.0]),
           "lamk": [float(x) for x in lamk], "rmax": rmax, "switch": switch}
    if C.mode == "cam":
        out["alpha"] = float(np.exp(best.x[4]))
    if gt is not None:
        cams = C.cams(best.x)
        out["pose_err"] = [list(pose_error(cv2.Rodrigues(cams[k, :3].reshape(3, 1))[0], cams[k, 3:], gt[k][0], gt[k][1]))
                           for k in range(nf)]
    return out


def gyro_rotations(Rgt, unit, deg):
    """GT rotations perturbed by exp([e_k]x), e_k = deg * unit_k (degrees per axis)."""
    return [cv2.Rodrigues(np.radians(deg) * unit[k].reshape(3, 1))[0] @ Rgt[k] for k in range(len(Rgt))]


# ----------------------------------------------------------------------------- subcommands

def parse_seq(sd):
    """.../traj/<cls>/s<s>/<item> -> (cls, s, item)."""
    parts = sd.rstrip("/").split("/")
    return parts[-3], float(parts[-2][1:]), parts[-1]


def cmd_select(a):
    """Twin-pair subsets: every pair when a level has <= n, else one pair per recording plus a uniform fill (the
    composition stays proportional and every recording is present). Both twins of each pair are listed."""
    rng = np.random.default_rng(a.seed)
    want = {float(x): int(n) for x, n in (t.split(":") for t in a.levels.split(","))}
    pairs = {}
    for l in open(a.full_list):
        sd = l.strip()
        if not sd or (a.contains and a.contains not in sd):
            continue
        cls, s, item = parse_seq(sd)
        if s in want:
            pairs.setdefault((s, item), {})[cls] = sd
    out = []
    for s, n in sorted(want.items()):
        cand = sorted(k for k, v in pairs.items() if k[0] == s and set(v) == {"scene", "print"})
        if len(cand) > n:
            byrec = {}
            for k in cand:
                byrec.setdefault(k[1].rsplit("_", 1)[0], []).append(k)
            first = [v[rng.integers(len(v))] for _, v in sorted(byrec.items())]
            rest = [k for k in cand if k not in set(first)]
            fill = [rest[i] for i in rng.choice(len(rest), max(0, n - len(first)), replace=False)] if n > len(first) else []
            cand = sorted(first + fill)
        print(f"  s={s}: {len(cand)} pairs, {len({k[1].rsplit('_', 1)[0] for k in cand})} recordings")
        out += [pairs[k][c] for k in cand for c in ("scene", "print")]
    with open(a.out_list, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"[select] {len(out)} sequences -> {a.out_list}")


def cmd_corr(a):
    """Flow and correspondences exactly as refine_ba.main (per-sequence seeded subsample), saved compactly."""
    from refine_mc import Flow, load_frames
    import torch
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][a.shard::a.n_shards]
    os.makedirs(a.out_dir, exist_ok=True)
    flow = Flow("cuda")
    print(f"[corr] n_seq={len(seqs)} gpu={torch.cuda.get_device_name(0)}", flush=True)
    t0 = time.time()
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        src = os.path.join(a.in_root, a.model, key + ".npz"); of = os.path.join(a.out_dir, key + ".npz")
        if os.path.exists(of) or not os.path.exists(src):
            continue
        z = dict(np.load(src, allow_pickle=True))
        D0, f0, c, U, V, rho0, pc = frame0_grid(z)
        ih, iw = D0.shape; ims = load_frames(sd, a.res, hw=(ih, iw))
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        P, FL, DP = [], [], []
        for k in range(1, len(ims)):
            fl, ok = flow(ims[0], ims[k]); fl_np, ok_np = fl.cpu().numpy(), ok.cpu().numpy()
            p0 = textured_sample(ims[0], ok_np)
            if len(p0) > a.n_corr:
                p0 = p0[rng.choice(len(p0), a.n_corr, replace=False)]
            xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
            P.append(p0.astype(np.int16)); FL.append(fl_np[yi, xi].astype(np.float32)); DP.append(z["depth_z"][0][yi, xi].astype(np.float32))
        Rm = [quat_to_R(qq) for qq in z["cam_quats"].astype(np.float64)]
        cm = []
        for k in range(1, len(ims)):
            Rk = Rm[k].T @ Rm[0]; tk = Rm[k].T @ (z["cam_trans"][0] - z["cam_trans"][k])
            cm.append(np.r_[cv2.Rodrigues(Rk)[0].ravel(), tk])
        np.savez(of, seq_dir=sd, key=key, f0=f0, c=c, hw=np.array([ih, iw]), pc=pc, cam_model=np.array(cm),
                 n=np.array([len(p) for p in P]), p0=np.concatenate(P), fl=np.concatenate(FL), d0=np.concatenate(DP))
        if i % 100 == 0:
            print(f"  {i}/{len(seqs)} {key[-60:]} {time.time() - t0:.0f}s", flush=True)
    print("[corr] done", flush=True)


def load_corr(f):
    """refine_ba's data tuples, region ids and inputs from a corr file (bit-identical to its in-run arrays)."""
    d = np.load(f, allow_pickle=True)
    f0, c, pc = float(d["f0"]), d["c"].astype(np.float64), d["pc"]
    ih, iw = [int(x) for x in d["hw"]]
    data, rids, pts, i = [], [], [], 0
    for n in d["n"]:
        p0 = d["p0"][i:i + n].astype(np.float64); q = p0 + d["fl"][i:i + n].astype(np.float64)
        rho0p = 1.0 / np.maximum(d["d0"][i:i + n].astype(np.float64), 1e-6); i += n
        u, v = (p0[:, 0] - c[0]) / f0, (p0[:, 1] - c[1]) / f0
        data.append((u, v, rho0p, pc[0] * u + pc[1] * v + pc[2], q, f0, c))
        rids.append(np.minimum(G - 1, (p0[:, 1] * G / ih).astype(int)) * G + np.minimum(G - 1, (p0[:, 0] * G / iw).astype(int)))
        pts.append((p0, q))
    return str(d["seq_dir"]), str(d["key"]), f0, c, d["cam_model"].astype(np.float64), data, rids, pts


def gt_cams(meta, nf):
    """Relative GT cameras frame 0 -> k (x_k = R x_0 + t)."""
    cs = meta["cams"]; R0, t0 = np.asarray(cs[0]["R_cw"], float), np.asarray(cs[0]["t_cw"], float)
    out = []
    for k in range(1, nf + 1):
        Rk, tk = np.asarray(cs[k]["R_cw"], float), np.asarray(cs[k]["t_cw"], float)
        Rr = Rk @ R0.T; out.append((Rr, tk - Rr @ t0))
    return out


def fit_one(f):
    t_start = time.time()
    sd, key, f0, c, cam_model, data, rids, pts = load_corr(f)
    nf = len(data)
    meta = json.load(open(os.path.join(sd, "meta.json")))
    cls, s, item = parse_seq(sd)
    rec = {"key": key, "seq_dir": sd, "cls": cls, "s": s, "item": item, "s_ach": float(meta.get("s_achieved", s)),
           "f0": f0, "f_gt": float(meta["K"][0][0]), "n_pts": [len(p) for p, _ in pts], "var": {}}
    try:
        from oracle_parallax import parallax
        rec.update(parallax(sd.replace("/traj/print/", "/traj/scene/")))
    except Exception as e:
        rec["par_err"] = str(e)[:200]
    e_rot = [rotation_free_focal(p0, q, f0, c)[0] if len(p0) >= 30 else 0.0 for p0, q in pts]
    rec["e_rot"] = e_rot
    gt = gt_cams(meta, nf)
    Rgt = [g[0] for g in gt]; tgt = np.array([g[1] for g in gt])
    rec["var"]["ref"] = run_variant(Cams("ref", nf), data, rids, nf, e_rot, cam_model.ravel(), gt)
    # one gyro-noise unit draw per twin pair (both twins see the same gyro error), scaled by each level
    unit = np.random.default_rng(zlib.crc32(key.replace("__print__", "__scene__").encode()) ^ 0x5EED).normal(size=(nf, 3))
    for deg in GYRO_DEG:
        Rg = gyro_rotations(Rgt, unit, deg)
        rv = np.array([cv2.Rodrigues(Rk)[0].ravel() for Rk in Rg])
        e_known = [rot_null(p0, q, f0, c, Rk) for (p0, q), Rk in zip(pts, Rg)]
        rec["var"][f"rot{deg:g}"] = run_variant(Cams("rot", nf, rv=rv), data, rids, nf, e_known, cam_model[:, 3:].ravel(), gt)
        if deg == 0:
            e_known0, rv0 = e_known, rv
        else:                                                      # the same gyro reading within its 3-sigma box
            sd = np.radians(deg)
            e_box = [rot_null(p0, q, f0, c, Rk, box=3 * sd) for (p0, q), Rk in zip(pts, Rg)]
            rec["var"][f"rotb{deg:g}"] = run_variant(Cams("rotb", nf, Rg=Rg, sd=sd), data, rids, nf, e_box,
                                                     np.r_[np.zeros(3 * nf), cam_model[:, 3:].ravel()], gt)
    tn = np.linalg.norm(tgt, axis=1)
    if (tn > 1e-9).all():
        a0 = float(np.median(np.linalg.norm(cam_model[:, 3:], axis=1) / tn))
        rec["var"]["cam"] = run_variant(Cams("cam", nf, rv=rv0, tgt=tgt), data, rids, nf, e_known0, np.array([np.log(max(a0, 1e-6))]), gt)
    else:                                                          # s = 0: no translation, the scale is undefined
        rec["var"]["cam"] = {"ok": False, "why": "no GT translation"}
    rec["runtime_s"] = time.time() - t_start
    return rec


def _fit_safe(f):
    try:
        return fit_one(f)
    except Exception as e:
        return {"file": f, "error": repr(e)[:300]}


def cmd_fit(a):
    from multiprocessing import Pool
    files = sorted(glob.glob(os.path.join(a.corr_dir, "*.npz")))[a.shard::a.n_shards]
    done = set()
    if os.path.exists(a.out_jsonl):
        for l in open(a.out_jsonl):
            try:
                done.add(json.loads(l).get("key"))
            except Exception:
                pass
    files = [f for f in files if os.path.basename(f)[:-4] not in done]
    if a.limit:
        files = files[:a.limit]
    print(f"[fit] {len(files)} sequences, {a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool, open(a.out_jsonl, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(_fit_safe, files, chunksize=1)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    print("[fit] done", flush=True)


_GY = None


def fitgyro_one(f):
    """S7b: the real-gyro variants on one sequence (gyro rotations from gyro_eth.py): rotg = the gyro reading taken as
    exact, rotgb / rotgbw = the reading within +-3 sd boxes (robust and wide sd), for bias lwo (and none); ref,
    rot0 and rotb0.05 are copied from the S7 fit of the same points (same code path)."""
    gy, sd, base = _GY
    sdir, key, f0, c, cam_model, data, rids, pts = load_corr(f)
    nf = len(data)
    rec = dict(base[key]); rec["var"] = {v: base[key]["var"][v] for v in ("ref", "rot0", "rotb0.05")}
    t0 = time.time()
    gt = gt_cams(json.load(open(os.path.join(sdir, "meta.json"))), nf)
    for bias in ("lwo", "none"):
        Rg = [np.asarray(R) for R in gy[key][bias]["R"]]
        rv = np.array([cv2.Rodrigues(Rk)[0].ravel() for Rk in Rg])
        tag = "" if bias == "lwo" else "_nobias"
        e_known = [rot_null(p0, q, f0, c, Rk) for (p0, q), Rk in zip(pts, Rg)]
        rec["var"]["rotg" + tag] = run_variant(Cams("rot", nf, rv=rv), data, rids, nf, e_known, cam_model[:, 3:].ravel(), gt)
        for j, sdj in enumerate(sd if bias == "lwo" else sd[:1]):           # boxes: robust sigma (rotgb), wide (rotgbw)
            name = ("rotgb", "rotgbw")[j] + tag
            e_box = [rot_null(p0, q, f0, c, Rk, box=3 * sdj) for (p0, q), Rk in zip(pts, Rg)]
            rec["var"][name] = run_variant(Cams("rotb", nf, Rg=Rg, sd=sdj), data, rids, nf, e_box,
                                           np.r_[np.zeros(3 * nf), cam_model[:, 3:].ravel()], gt)
    rec["gyro_err_meta_deg"] = np.degrees(np.linalg.norm(gy[key]["lwo"]["err_meta_rotvec"], axis=1)).tolist()
    rec["runtime_gyro_s"] = time.time() - t0
    return rec


def _fitgyro_safe(f):
    try:
        return fitgyro_one(f)
    except Exception as e:
        return {"file": f, "error": repr(e)[:300]}


def cmd_fitgyro(a):
    """S7b fits for the sequences that have real-gyro rotations (ETH3D)."""
    global _GY
    from multiprocessing import Pool
    gy = json.load(open(a.gyro_json))
    sd = [np.radians(float(x)) for x in a.sd_deg.split(",")]
    base = {}
    for l in open(a.base_jsonl):
        r = json.loads(l)
        if "key" in r and r["key"] in gy["twins"]:
            base[r["key"]] = r
    _GY = (gy["twins"], sd, base)
    files = [os.path.join(a.corr_dir, k + ".npz") for k in sorted(base)]
    print(f"[fitgyro] {len(files)} sequences, box sd {np.round(np.degrees(sd), 4).tolist()} deg, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool, open(a.out_jsonl, "w") as fh:
        for i, r in enumerate(pool.imap_unordered(_fitgyro_safe, files, chunksize=1)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    print("[fitgyro] done", flush=True)


def cluster_mean(recs, vals, mask, B=2000, seed=0):
    """Mean over mask and a scene-cluster percentile bootstrap CI (ood_scenes.ood_scene clusters)."""
    m = np.asarray(mask, bool)
    if not m.any():
        return [None, None, None, 0]
    v = np.asarray(vals, float)[m]
    sc = [r["scene"] for r, k in zip(recs, m) if k]; us = sorted(set(sc)); idx = {x: i for i, x in enumerate(us)}
    cid = np.array([idx[x] for x in sc]); C = len(us)
    n_c = np.bincount(cid, minlength=C).astype(float); s_c = np.bincount(cid, weights=v, minlength=C)
    d = np.random.default_rng(seed).integers(0, C, size=(B, C))
    est = s_c[d].sum(1) / np.maximum(n_c[d].sum(1), 1)
    lo, hi = np.percentile(est, [2.5, 97.5])
    return [float(v.mean()), float(lo), float(hi), int(m.sum())]


def cluster_diff(recs, va, vb, mask, B=2000, seed=0):
    """Paired difference mean(va - vb) over mask with a scene-cluster bootstrap CI."""
    return cluster_mean(recs, np.asarray(va, float) - np.asarray(vb, float), mask, B, seed)


def cmd_eval(a):
    from ood_scenes import ood_scene
    from score import auc
    rows, rel = {}, {}
    for p in a.reports.split(","):
        rep = json.load(open(p))
        for k in rep:
            if k.startswith("f1_ood") and k.endswith("_rows") and "_raw" not in k:
                rows[k[3:-5]] = rep[k]; rel[k[3:-5]] = rep[k[:-5] + "_relief"]
    recs, n_err = [], 0
    for path in a.fit_jsonl.split(","):
        for l in open(path):
            r = json.loads(l)
            if "error" in r:
                n_err += 1; continue
            st = "ooddev" if "/f1_ooddev" in r["seq_dir"] else "ood" + ("tum" if r["item"].startswith("tum-") else "eth")
            key = next((k for k in rows.get(st, {}).get(r["item"], {}) if abs(float(k) - r["s"]) < 1e-9), None)
            if key is None or r["cls"] not in rows[st][r["item"]][key]:
                continue
            r.update(set=st, rec=r["item"].rsplit("_", 1)[0], q=float(rows[st][r["item"]][key][r["cls"]]),
                     rel=float(rel[st][r["item"]][key]))
            r["scene"] = ood_scene(r["rec"])
            for rd in a.raw_dirs.split(","):                      # the stored decision-free run (reproduction check)
                fz = os.path.join(rd, r["key"] + ".npz")
                if os.path.exists(fz):
                    z = np.load(fz, allow_pickle=True); h = z["rba_hyp"]; rg = z["rba_regions"]; okr = rg[:, 1] >= MIN_REG
                    rm = float(np.max(rg[okr, 0])) if okr.any() else float("nan")
                    r["stored"] = {"gate": bool(z["rba_gate"]), "lr0": float(h[5]), "lrm": float(h[6]), "rmax": rm,
                                   "switch": bool(z["rba_gate"] and h[5] > LR_T and h[5] >= h[6] and rm == rm and rm < LAM_MAX)}
                    break
            recs.append(r)
    print(f"[eval] {len(recs)} sequences with base rows ({n_err} fit errors)", flush=True)
    variants = a.variants.split(",") if a.variants else ["ref"] + [f"rot{d:g}" for d in GYRO_DEG] + [f"rotb{d:g}" for d in GYRO_DEG if d > 0] + ["cam"]
    groups = {"dev": ["ooddev"], "test": ["oodtum", "oodeth"], "test_tum": ["oodtum"], "test_eth": ["oodeth"]}
    out = {"n": len(recs), "n_fit_errors": n_err, "groups": {}}
    st_ = [r for r in recs if "stored" in r and r["var"]["ref"].get("ok")]
    out["ref_vs_stored"] = {"n": len(st_), "gate_agree": float(np.mean([r["stored"]["gate"] == r["var"]["ref"]["gate"] for r in st_])),
                            "switch_agree": float(np.mean([r["stored"]["switch"] == r["var"]["ref"]["switch"] for r in st_])),
                            "lr0_spearman": None}
    if st_:
        from scipy.stats import spearmanr
        out["ref_vs_stored"]["lr0_spearman"] = float(spearmanr([r["stored"]["lr0"] for r in st_], [r["var"]["ref"]["lr0"] for r in st_])[0])
        out["ref_vs_stored"]["stored_switch_rate"] = float(np.mean([r["stored"]["switch"] for r in st_]))
        out["ref_vs_stored"]["ref_switch_rate"] = float(np.mean([r["var"]["ref"]["switch"] for r in st_]))
    for g, sets in groups.items():
        Rg = [r for r in recs if r["set"] in sets]
        if not Rg:
            continue
        s = np.array([r["s"] for r in Rg]); pr = np.array([r["cls"] == "print" for r in Rg])
        sc = np.array([r["cls"] == "scene" and r["rel"] >= 0.02 for r in Rg])
        b3 = np.array([r["q"] > 0.5 for r in Rg], float)
        sw = {v: np.array([bool(r["var"].get(v, {}).get("switch", False)) for r in Rg], float) for v in variants}
        q3 = {v: np.where(sw[v] > 0, 0.0, b3) for v in variants}
        get = lambda v, k, dflt=np.nan: np.array([r["var"].get(v, {}).get(k, dflt) if r["var"].get(v, {}).get("ok") else dflt for r in Rg], float)
        per_s = {}
        for x in sorted(set(s)):
            mp, ms = (s == x) & pr, (s == x) & sc
            ent = {"n_print": int(mp.sum()), "n_scene": int(ms.sum()),
                   "par_med_px": float(np.nanmedian([r.get("par_med", np.nan) for r, k in zip(Rg, mp) if k])) if mp.any() else None,
                   "base": {"print": cluster_mean(Rg, b3, mp), "scene": cluster_mean(Rg, b3, ms)}, "var": {}}
            for v in variants:
                e = {"print_p3d": cluster_mean(Rg, q3[v], mp), "scene_p3d": cluster_mean(Rg, q3[v], ms),
                     "print_switch": cluster_mean(Rg, sw[v], mp), "scene_switch": cluster_mean(Rg, sw[v], ms),
                     "print_gate": cluster_mean(Rg, get(v, "gate", 0.0), mp), "scene_gate": cluster_mean(Rg, get(v, "gate", 0.0), ms),
                     "print_fit_ok": float(np.nanmean(get(v, "fit_ok", 0.0)[mp])) if mp.any() else None,
                     "lam_free_med": [float(np.nanmedian(get(v, "lam")[mp])) if mp.any() else None, float(np.nanmedian(get(v, "lam")[ms])) if ms.any() else None],
                     "lr0_med": [float(np.nanmedian(get(v, "lr0")[mp])) if mp.any() else None, float(np.nanmedian(get(v, "lr0")[ms])) if ms.any() else None],
                     "rmax_med": [float(np.nanmedian(get(v, "rmax")[mp])) if mp.any() else None, float(np.nanmedian(get(v, "rmax")[ms])) if ms.any() else None],
                     "e_null_max_med": [float(np.nanmedian([max(r["var"][v]["e_null"]) for r, k in zip(Rg, m) if k and r["var"].get(v, {}).get("ok")] or [np.nan])) for m in (mp, ms)],
                     "fit_err_med": [float(np.nanmedian([np.median(r["var"][v]["errs"]) for r, k in zip(Rg, m) if k and r["var"].get(v, {}).get("ok")] or [np.nan])) for m in (mp, ms)]}
                lr0 = get(v, "lr0"); okp, oks = mp & np.isfinite(lr0), ms & np.isfinite(lr0)
                e["auc_lr0"] = auc(lr0[okp], lr0[oks]) if okp.sum() >= 5 and oks.sum() >= 5 else None
                rmx = -get(v, "rmax"); okp, oks = mp & np.isfinite(rmx), ms & np.isfinite(rmx)
                e["auc_-rmax"] = auc(rmx[okp], rmx[oks]) if okp.sum() >= 5 and oks.sum() >= 5 else None
                if v != "ref":
                    e["print_p3d_minus_ref"] = cluster_diff(Rg, q3[v], q3["ref"], mp)
                    e["scene_p3d_minus_ref"] = cluster_diff(Rg, q3[v], q3["ref"], ms)
                ent["var"][v] = e
            per_s[str(x)] = ent
        out["groups"][g] = per_s
    # sensitivity: the LR threshold re-chosen per variant on the dev subset with RBA-select's pre-registered scene
    # criterion (LOG 23 Oct 01:15: pooled scene P(3D) drop over s > 0 <= 0.02, <= 0.05 at every level with >= 30 scenes;
    # smallest passing tau), then applied once to the test subset
    def sw_tau(r, v, tau):
        x = r["var"].get(v, {})
        return bool(x.get("ok") and x["gate"] and x["lr0"] > tau and x["lr0"] >= x["lrm"] and x["rmax"] == x["rmax"] and x["rmax"] < LAM_MAX)
    dev = [r for r in recs if r["set"] == "ooddev"]; test = [r for r in recs if r["set"] in ("oodtum", "oodeth")]
    out["tau_dev"] = {}
    for v in variants:
        pick, at = None, None
        for tau in (5000, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 1e7):
            drops = []
            for x in sorted({r["s"] for r in dev if r["s"] > 0}):
                m = [r for r in dev if r["s"] == x and r["cls"] == "scene" and r["rel"] >= 0.02]
                if m:
                    drops.append((np.mean([r["q"] > 0.5 for r in m]) - np.mean([r["q"] > 0.5 and not sw_tau(r, v, tau) for r in m]), len(m)))
            pooled = sum(d * n for d, n in drops) / max(sum(n for _, n in drops), 1)
            worst = max([d for d, n in drops if n >= 30] or [0.0])
            if pooled <= 0.02 and worst <= 0.05:
                pick, at = tau, [float(pooled), float(worst)]
                break
        ent = {"tau": pick, "dev_scene_drop_pooled_worst": at, "test": {}}
        if pick is not None:
            for x in sorted({r["s"] for r in test}):
                P = [r for r in test if r["s"] == x and r["cls"] == "print"]
                Sc = [r for r in test if r["s"] == x and r["cls"] == "scene" and r["rel"] >= 0.02]
                q3 = lambda rr: np.array([r["q"] > 0.5 and not sw_tau(r, v, pick) for r in rr], float)
                ent["test"][str(x)] = {"print_p3d": cluster_mean(P, q3(P), np.ones(len(P), bool)),
                                       "scene_p3d": cluster_mean(Sc, q3(Sc), np.ones(len(Sc), bool))}
        out["tau_dev"][v] = ent
    json.dump(out, open(a.out_json, "w"), indent=1)
    for v, ent in out["tau_dev"].items():
        print(f"tau_dev {v}: tau {ent['tau']} dev drop {ent['dev_scene_drop_pooled_worst']} test " +
              " ".join(f"s={x}: {t['print_p3d'][0]:.2f}/{t['scene_p3d'][0]:.2f}" for x, t in ent["test"].items()), flush=True)
    for g, per_s in out["groups"].items():
        print(f"== {g}")
        for x, ent in per_s.items():
            line = f"  s={x:5s} n={ent['n_print']}/{ent['n_scene']} base {ent['base']['print'][0]:.2f}/{ent['base']['scene'][0] if ent['base']['scene'][0] is not None else float('nan'):.2f}"
            for v, e in ent["var"].items():
                pp, sp = e["print_p3d"][0], e["scene_p3d"][0]
                line += f" | {v} {pp:.2f}/{sp if sp is not None else float('nan'):.2f} g{e['print_gate'][0]:.2f}"
            print(line, flush=True)
    print("ref vs stored:", out["ref_vs_stored"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select"); p.add_argument("--full_list", required=True); p.add_argument("--out_list", required=True)
    p.add_argument("--levels", required=True, help="s:n_pairs,... e.g. 0:60,0.01:300,0.02:300")
    p.add_argument("--contains", default=None); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("corr"); p.add_argument("--seq_list", required=True); p.add_argument("--in_root", required=True)
    p.add_argument("--model", default="vggt"); p.add_argument("--out_dir", required=True); p.add_argument("--res", type=int, default=518)
    p.add_argument("--n_corr", type=int, default=1500); p.add_argument("--shard", type=int, default=0); p.add_argument("--n_shards", type=int, default=1)
    p = sub.add_parser("fit"); p.add_argument("--corr_dir", required=True); p.add_argument("--out_jsonl", required=True)
    p.add_argument("--shard", type=int, default=0); p.add_argument("--n_shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    p = sub.add_parser("fitgyro"); p.add_argument("--corr_dir", required=True); p.add_argument("--gyro_json", required=True)
    p.add_argument("--base_jsonl", required=True); p.add_argument("--out_jsonl", required=True)
    p.add_argument("--sd_deg", required=True, help="box half-widths / 3 (deg), comma list: robust sigma, wide (S7b: 0.0707,0.3520)")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    p = sub.add_parser("eval"); p.add_argument("--fit_jsonl", required=True); p.add_argument("--out_json", required=True)
    p.add_argument("--variants", default=None, help="comma list; default: the S7 variants")
    p.add_argument("--reports", default=f"{S}/outputs/harness/base_dev/report_v3_vggt.json,{S}/outputs/harness/base/report_v3_vggt.json")
    p.add_argument("--raw_dirs", default=f"{S}/outputs/harness/rba_dev4_raw/vggt,{S}/outputs/harness/rba_sel4_raw/vggt")
    a = ap.parse_args()
    {"select": cmd_select, "corr": cmd_corr, "fit": cmd_fit, "fitgyro": cmd_fitgyro, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
