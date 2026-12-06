"""Why does the frozen rule flatten a few real ARKit room windows? (A6b sq windows, VGGT; CPU only, no model run.)

Hypothesis (as H14b on ETH3D): the translation gate opens because the pure-rotation part of the hand-held motion is not
explained under the rule's camera assumptions: the model's focal length searched only within 0.8-1.25 x, and the principal
point at the image centre. Our square ARKit crop is centred on the TV, so the true principal point can sit off centre.

Per window (sq variant, 518 x 518 model grid):
  GT K of frame 0 (nearest vga_wide .pincam), GT world-to-camera rotations at the four timestamps (slerp of the 10 Hz traj,
  as a6b_arkit.Scene), the upright rotation rot_k and the crop of meta.json.
  Exact pure-rotation correspondences: raw pixel p0 -> K R_k R_0^T K^-1 p0, mapped to the model grid (upright, crop, scale).
  refine_ra.rotation_free_focal on them with
    A  model focal, frozen grid 0.8-1.25 x, principal point at the grid centre   (what the rule does)
    B  model focal, wide grid 0.33-3 x (60 log steps), grid centre
    C  GT focal only, grid centre                                                   (isolates the principal point)
    D  GT focal, GT principal point                                                 (sanity: ~0)
  rho = max over frames of the median residual (px), as the gate uses it.
Also the GT / model focal ratio, the principal-point offset, the saved RAFT-based rotation residual (rba_info[:, 1]) and the
frozen rule's outcome (a6_common.rule_record).
Run (Big Red, scratch env): python ark_focal_check.py --root $S/a6b/ark --out ark_focal_<k>.json --shard <k>/<n>
"""
import argparse, json, os, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FW, FH, SQ = 640, 480, 518
GRID_A = np.linspace(0.8, 1.25, 10)
GRID_B = np.exp(np.linspace(np.log(0.33), np.log(3.0), 60))
THR = 0.8


def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def read_traj(path):
    """-> timestamps [N], world-to-camera R [N, 3, 3] (a6b_arkit.read_traj)."""
    ts, Rs = [], []
    for line in open(path):
        tok = line.split()
        if len(tok) == 7:
            ts.append(float(tok[0])); Rs.append(rodrigues(np.array(tok[1:4], float)))
    ts, Rs = np.array(ts), np.stack(Rs)
    ts, o = np.unique(ts, return_index=True)
    return ts, Rs[o]


def rot_at(ts, Rs, tq):
    from scipy.spatial.transform import Rotation, Slerp
    tq = min(max(tq, ts[0]), ts[-1])
    return Slerp(ts, Rotation.from_matrix(Rs))([tq]).as_matrix()[0]


def read_K(zip_path, t0):
    best = None
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if n.endswith(".pincam"):
                t = float(os.path.basename(n).rsplit("_", 1)[1][:-len(".pincam")])
                if best is None or abs(t - t0) < abs(best[0] - t0):
                    best = (t, n)
        w, h, fx, fy, cx, cy = np.array(z.read(best[1]).decode().split(), float)
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def read_K_all(zip_path):
    """All per-frame intrinsics of one scan: (timestamps [N], K [N, 3, 3]); read once per scan."""
    ts, Ks = [], []
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if n.endswith(".pincam"):
                ts.append(float(os.path.basename(n).rsplit("_", 1)[1][:-len(".pincam")]))
                w, h, fx, fy, cx, cy = np.array(z.read(n).decode().split(), float)
                Ks.append(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
    return np.array(ts), np.stack(Ks)


def upright(p, k):
    """Stored-frame pixels -> upright pixels (a6b_arkit.rot_pts)."""
    x, y = p[:, 0], p[:, 1]
    if k == 0:
        return p.copy()
    if k == 1:
        return np.stack([FH - y, x], 1)
    if k == 2:
        return np.stack([FW - x, FH - y], 1)
    return np.stack([y, FW - x], 1)


def stored(u, k):
    """Upright pixels -> stored-frame pixels (inverse of upright)."""
    a, b = u[:, 0], u[:, 1]
    if k == 0:
        return u.copy()
    if k == 1:
        return np.stack([b, FH - a], 1)
    if k == 2:
        return np.stack([FW - a, FH - b], 1)
    return np.stack([FW - b, a], 1)


def model_to_raw(p, crop, k):
    s = (crop[3] - crop[1]) / SQ                       # the crop side (480) over the model grid (518)
    return stored(p * s + np.array([crop[0], crop[1]], float), k)


def raw_to_model(q, crop, k):
    s = (crop[3] - crop[1]) / SQ
    return (upright(q, k) - np.array([crop[0], crop[1]], float)) / s


def gt_on_grid(K, crop, k):
    """GT focal and principal point on the model grid."""
    pp = raw_to_model(np.array([[K[0, 2], K[1, 2]]]), crop, k)[0]
    return K[0, 0] * SQ / (crop[3] - crop[1]), pp


def pure_rotation_pairs(K, R_rel, crop, k, step=6):
    """Exact correspondences of a pure rotation R_rel (camera 0 -> camera k) on the central 80 % of the model grid."""
    ys, xs = np.mgrid[int(.1 * SQ):int(.9 * SQ):step, int(.1 * SQ):int(.9 * SQ):step]
    p0 = np.c_[xs.ravel(), ys.ravel()].astype(float)
    r = model_to_raw(p0, crop, k)
    q = (K @ R_rel @ np.linalg.inv(K) @ np.c_[r, np.ones(len(r))].T).T
    q = raw_to_model(q[:, :2] / q[:, 2:3], crop, k)
    ok = (q[:, 0] >= 0) & (q[:, 0] < SQ) & (q[:, 1] >= 0) & (q[:, 1] < SQ)
    return p0[ok], q[ok]


def rhos(K, Rs_w2c, crop, k, f_model):
    from refine_ra import rotation_free_focal
    c = (SQ - 1) / 2
    f_gt, pp = gt_on_grid(K, crop, k)
    out = {"A": [], "B": [], "C": [], "D": []}
    for Rk in Rs_w2c[1:]:
        a, b = pure_rotation_pairs(K, Rk @ Rs_w2c[0].T, crop, k)
        if len(a) < 30:
            continue
        out["A"].append(rotation_free_focal(a, b, f_model, c, GRID_A)[0])
        out["B"].append(rotation_free_focal(a, b, f_model, c, GRID_B)[0])
        out["C"].append(rotation_free_focal(a, b, f_gt, c, np.array([1.0]))[0])
        out["D"].append(rotation_free_focal(a, b, f_gt, pp, np.array([1.0]))[0])
    return {kk: (float(max(v)) if v else float("nan")) for kk, v in out.items()}, f_gt, pp


def key_of(wdir):
    key = wdir.rstrip("/").replace("/", "__")
    return key[-180:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th window starting at k (Slurm array)")
    a = ap.parse_args()
    from a6_common import rule_record
    wins = [l.strip() for l in open(os.path.join(a.root, "lists/ark_sq.txt")) if l.strip()]
    flat31 = {l.strip().rstrip("/") for l in open(os.path.join(a.root, "lists/ark_sq_rule_flattened_room.txt")) if l.strip()}
    if a.limit:
        wins = wins[:a.limit] + [w for w in wins[a.limit:] if w.rstrip("/") in flat31]
    k_sh, n_sh = (int(x) for x in a.shard.split("/"))
    wins = wins[k_sh::n_sh]
    traj_cache, k_cache, rows = {}, {}, []
    for i, wd in enumerate(wins):
        m = json.load(open(os.path.join(wd, "meta.json")))
        sid = str(m["scene"]); sd = os.path.join(a.root, "scenes", sid)
        if sid not in traj_cache:
            traj_cache[sid] = read_traj(os.path.join(sd, "lowres_wide.traj"))
        ts, Rs = traj_cache[sid]
        Rw = np.stack([rot_at(ts, Rs, t) for t in m["ts"]])
        if sid not in k_cache:
            k_cache[sid] = read_K_all(os.path.join(sd, "vga_wide_intrinsics.zip"))
        kt = k_cache[sid]
        K = kt[1][int(np.argmin(np.abs(kt[0] - m["ts"][0])))]
        key = key_of(wd)
        base = raw = None
        for part in ("sq_00", "sq_01"):
            p = os.path.join(a.root, "outputs", part, "base/vggt", key + ".npz")
            if os.path.exists(p):
                base = np.load(p, allow_pickle=True)
                rp = os.path.join(a.root, "outputs", part, "rba_raw/vggt", key + ".npz")
                raw = np.load(rp, allow_pickle=True) if os.path.exists(rp) else None
                break
        if base is None:
            continue
        f_model = float(base["focal_px"][0]) * SQ / float(base["res"])
        rr, f_gt, pp = rhos(K, Rw, m["crop"], int(m["rot_k"]), f_model)
        rec = rule_record(raw) if raw is not None else {"outcome": "missing"}
        ang = [float(np.degrees(np.arccos(np.clip((np.trace(R @ Rw[0].T) - 1) / 2, -1, 1)))) for R in Rw[1:]]
        rows.append(dict(name=os.path.basename(wd.rstrip("/")), level=m["level"], s_ach=m["s_ach"], rot_k=int(m["rot_k"]),
                         flat31=wd.rstrip("/") in flat31, outcome=rec.get("outcome"), switch=bool(rec.get("switch", False)),
                         gate=int(rec.get("gate", 0)), rot_saved=rec.get("rot"), fit=rec.get("fit"), lr0=rec.get("lr0"),
                         rmax=rec.get("rmax"), f_model=f_model, f_gt=f_gt, ratio=f_gt / f_model,
                         pp_dx=float(pp[0] - (SQ - 1) / 2), pp_dy=float(pp[1] - (SQ - 1) / 2), rot_deg_max=max(ang),
                         rhoA=rr["A"], rhoB=rr["B"], rhoC=rr["C"], rhoD=rr["D"]))
        if i % 200 == 0:
            print(i, len(rows), flush=True)
    json.dump(rows, open(a.out, "w"))
    print("rows", len(rows), "flat31", sum(r["flat31"] for r in rows))


if __name__ == "__main__":
    main()
