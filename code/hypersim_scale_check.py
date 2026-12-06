"""Units check of Hypersim poses vs depth (found 21 Oct: on ai_003_009 the GT relative translation had to be
scaled by ~0.75 to reproject SIFT matches with the GT depth). For each scene and several frame pairs
(i, i+1..i+3): SIFT matches with a RANSAC fundamental matrix (inliers only); 3D points from BOTH frames'
GT planar depth; robust fit of the translation scale c in X_j = R X_i + c t (Huber). c = 1 if poses
(asset units x meters_per_asset_unit) and depth_meters agree. Reports c per scene (median over pairs) and
the 3D residual before / after."""
import argparse, json, os
import numpy as np
import cv2
from scipy.optimize import least_squares


def pair_scale(sd, fr, K, i, j):
    a = cv2.imread(os.path.join(sd, f"frame.{i:04d}.jpg")); b = cv2.imread(os.path.join(sd, f"frame.{j:04d}.jpg"))
    za = np.load(os.path.join(sd, f"frame.{i:04d}.z.npy")).astype(np.float32); zb = np.load(os.path.join(sd, f"frame.{j:04d}.z.npy")).astype(np.float32)
    s = cv2.SIFT_create(4000); ka, da = s.detectAndCompute(a, None); kb, db = s.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 50 or len(kb) < 50:
        return None
    m = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.7 * x[1].distance]
    if len(m) < 50:
        return None
    pa = np.float32([ka[q.queryIdx].pt for q in m]); pb = np.float32([kb[q.trainIdx].pt for q in m])
    F, mf = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
    if mf is None:
        return None
    pa, pb = pa[mf.ravel() > 0], pb[mf.ravel() > 0]
    def back(p, z):
        zz = z[np.round(p[:, 1]).astype(int).clip(0, z.shape[0] - 1), np.round(p[:, 0]).astype(int).clip(0, z.shape[1] - 1)]
        return np.stack([(p[:, 0] + 0.5 - K[0, 2]) / K[0, 0], (p[:, 1] + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(p))], -1) * zz[:, None], zz
    Xa, za_ = back(pa, za); Xb, zb_ = back(pb, zb)
    ok = np.isfinite(za_) & np.isfinite(zb_) & (za_ > 0) & (zb_ > 0)
    if ok.sum() < 30:
        return None
    Xa, Xb = Xa[ok], Xb[ok]
    Ri, ti = np.asarray(fr[str(i)]["R_cw"]), np.asarray(fr[str(i)]["t_cw"]); Rj, tj = np.asarray(fr[str(j)]["R_cw"]), np.asarray(fr[str(j)]["t_cw"])
    R = Rj @ Ri.T; t = tj - R @ ti
    if np.linalg.norm(t) < 0.05:
        return None
    res = lambda p: ((Xa @ R.T + p[0] * t) - Xb).ravel()
    sol = least_squares(res, [1.0], loss="huber", f_scale=0.02)
    r0 = np.median(np.linalg.norm(res([1.0]).reshape(-1, 3), axis=1)); r1 = np.median(np.linalg.norm(sol.fun.reshape(-1, 3), axis=1))
    return float(sol.x[0]), float(r0), float(r1), float(np.linalg.norm(t))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj_root", required=True); ap.add_argument("--scenes", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_scenes", type=int, default=40)
    a = ap.parse_args()
    rep = {}
    for sc in [l.strip() for l in open(a.scenes) if l.strip()][:a.n_scenes]:
        sd = os.path.join(a.traj_root, sc)
        if not os.path.exists(os.path.join(sd, "cams.json")):
            continue
        c = json.load(open(os.path.join(sd, "cams.json"))); fr = c["frames"]; K = np.asarray(c["K"])
        good = sorted(int(k) for k, v in fr.items() if v["rgb_mean"] > 20 and v["z_med"] > 0.5)
        res = []
        for i in good[2:-4:8]:
            for d in (1, 2, 3):
                if i + d in good:
                    r = pair_scale(sd, fr, K, i, i + d)
                    if r:
                        res.append(r)
        if res:
            cs = np.array([r[0] for r in res])
            rep[sc] = {"mpau": c.get("meters_per_asset_unit"), "n_pairs": len(res), "scale_median": float(np.median(cs)),
                       "scale_iqr": [float(np.percentile(cs, 25)), float(np.percentile(cs, 75))],
                       "resid3d_before_m": float(np.median([r[1] for r in res])), "resid3d_after_m": float(np.median([r[2] for r in res]))}
            print(sc, json.dumps(rep[sc]), flush=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    allc = [v["scale_median"] for v in rep.values()]
    print("ALL scenes: median scale %.3f, IQR [%.3f, %.3f], n = %d" % (np.median(allc), np.percentile(allc, 25), np.percentile(allc, 75), len(allc)))
