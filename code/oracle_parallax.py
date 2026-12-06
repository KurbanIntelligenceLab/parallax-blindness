"""Ground-truth image-plane parallax of every twin pair, and a dominant-plane check of the matches.

Parallax (pixels, at the 518 render resolution): for each valid pixel x of the scene twin's frame 0,
the distance between where its true 3D point (GT depth) projects in frame N-1 and where the print's
point on the same ray (planar z = z_med) projects there. This is exactly the image evidence that
separates the twins, from GT only; it drives the T6 oracle-parallax gate. Reported per pair: median,
90th percentile and the fraction of pixels above 1 px (central 80%).
Dominant plane: among the scene twin's SIFT matches (frames 0 and N-1) that are inliers of a RANSAC
fundamental matrix, the fraction within 1 px of the best RANSAC homography. A high fraction means most
matched features lie on one plane, so a median-based statistic can call a 3D scene planar.
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np
import cv2
from analyze_all import central_mask


def parallax(sd):
    meta = json.load(open(os.path.join(sd, "meta.json")))
    K = np.asarray(meta["K"]); cams = meta["cams"]
    R0, t0 = np.asarray(cams[0]["R_cw"]), np.asarray(cams[0]["t_cw"])
    R1, t1 = np.asarray(cams[-1]["R_cw"]), np.asarray(cams[-1]["t_cw"])
    R = R1 @ R0.T; t = t1 - R @ t0                                  # frame 0 -> frame N-1
    d = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float32)
    h, w = d.shape
    m = central_mask(h, w) & (d > 0)
    vv, uu = np.nonzero(m)
    r = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0], (vv + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(uu))], -1)
    proj = lambda X: np.stack([K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2], K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]], -1)
    Xs = (r * d[m][:, None]) @ R.T + t
    Xp = (r * meta["z_med"]) @ R.T + t
    ok = (Xs[:, 2] > 0) & (Xp[:, 2] > 0)
    p = np.linalg.norm(proj(Xs[ok]) - proj(Xp[ok]), axis=1)
    return {"par_med": float(np.median(p)), "par_p90": float(np.percentile(p, 90)), "par_frac_gt1": float((p > 1).mean())}


def dominant_plane(sd):
    fr = sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))
    a, b = cv2.imread(fr[0], cv2.IMREAD_GRAYSCALE), cv2.imread(fr[-1], cv2.IMREAD_GRAYSCALE)
    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(a, None); kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return {"h_frac_of_f_inliers": None}
    mm = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in mm if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 20:
        return {"h_frac_of_f_inliers": None}
    pa = np.float32([ka[g.queryIdx].pt for g in good]); pb = np.float32([kb[g.trainIdx].pt for g in good])
    H, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 1.0)
    F, mf = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
    if H is None or mf is None:
        return {"h_frac_of_f_inliers": None}
    inl = mf.ravel() > 0
    e = np.linalg.norm(cv2.perspectiveTransform(pa[inl][None], H)[0] - pb[inl], axis=1)
    return {"h_frac_of_f_inliers": float((e < 1).mean())}


def measure(row):
    out = {"tag": row["tag"], "s": row["s"], "volume": row["volume"], "t_scene": row["t_scene"]}
    if row["s"] > 0:
        out.update(parallax(row["scene_dir"]))
        out.update(dominant_plane(row["scene_dir"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="twin type root (index_*.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=float, default=0.6612)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.root, "index_*.jsonl"))) for l in open(f) if l.strip()]
    with Pool(a.workers) as p:
        res = p.map(measure, rows, chunksize=8)
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    for s in sorted({r["s"] for r in res if r["s"] > 0}):
        sub = [r for r in res if r["s"] == s]
        det = lambda r: r["t_scene"] is not None and np.isfinite(r["t_scene"]) and r["t_scene"] > a.tau
        for name, grp in [("detected", [r for r in sub if det(r)]), ("undetected", [r for r in sub if not det(r)])]:
            if not grp:
                continue
            hf = [r["h_frac_of_f_inliers"] for r in grp if r.get("h_frac_of_f_inliers") is not None]
            print(f"s={s:.2f} {name:10s} n={len(grp):3d} parallax med {np.median([r['par_med'] for r in grp]):6.2f} px, "
                  f"p90 {np.median([r['par_p90'] for r in grp]):6.2f} px, frac>1px {np.median([r['par_frac_gt1'] for r in grp]):.2f} | "
                  f"H-frac of F-inliers {np.median(hf) if hf else float('nan'):.2f}", flush=True)
