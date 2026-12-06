"""Why do some render-twin scenes stay undetected by the classical test at large s (T2 addition a)?

For every render pair at s >= --s_min: detected = classical statistic of the scene twin > tau.
Per scene twin we measure (i) geometry: relative relief of the GT reference view (std of the
plane-fit residual of inverse depth / mean inverse depth, central 80%, as analyze_all.plane_resid)
and the depth-range ratio (p95 - p5) / median; (ii) texture / matching: SIFT ratio-test matches and
fundamental-matrix RANSAC inliers between frames 0 and N-1 (the same features stat_pair uses).
Undetected scenes are then classified as near-planar (relief below the 10th percentile of the
detected scenes at the same s), low-match (F-inliers below the 10th percentile of the detected), both,
or neither.
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np
import cv2
from analyze_all import plane_resid, central_mask


def measure(row):
    sd = row["scene_dir"]
    gt = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float32)
    m = central_mask(*gt.shape) & (gt > 0)
    relief = plane_resid(1 / np.where(m, gt, 1), m)
    z = gt[m]
    rng_ratio = float((np.percentile(z, 95) - np.percentile(z, 5)) / np.median(z))
    fr = sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))
    a, b = cv2.imread(fr[0], cv2.IMREAD_GRAYSCALE), cv2.imread(fr[-1], cv2.IMREAD_GRAYSCALE)
    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(a, None); kb, db = sift.detectAndCompute(b, None)
    n_good, n_finl = 0, 0
    if da is not None and db is not None and len(ka) >= 2 and len(kb) >= 2:
        mm = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
        good = [x[0] for x in mm if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        n_good = len(good)
        if n_good >= 8:
            pa = np.float32([ka[g.queryIdx].pt for g in good]); pb = np.float32([kb[g.trainIdx].pt for g in good])
            F, mf = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
            n_finl = int(mf.sum()) if mf is not None else 0
    return {"tag": row["tag"], "s": row["s"], "volume": row["volume"], "t_scene": row["t_scene"], "relief": relief,
            "depth_range_ratio": rng_ratio, "n_keypoints": len(ka), "n_matches": n_good, "n_f_inliers": n_finl}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="render twin root")
    ap.add_argument("--tau", type=float, default=0.6612)
    ap.add_argument("--s_min", type=float, default=0.08)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.root, "index_*.jsonl"))) for l in open(f) if l.strip()]
    rows = [r for r in rows if r["s"] >= a.s_min]
    with Pool(a.workers) as p:
        res = p.map(measure, rows, chunksize=8)
    for r in res:
        t = r["t_scene"]
        r["detected"] = bool(t is not None and np.isfinite(t) and t > a.tau)
    summ = {"tau": a.tau, "s_min": a.s_min, "per_s": []}
    for s in sorted({r["s"] for r in res}):
        sub = [r for r in res if r["s"] == s]
        det = [r for r in sub if r["detected"]]; und = [r for r in sub if not r["detected"]]
        rel10 = np.percentile([r["relief"] for r in det], 10); inl10 = np.percentile([r["n_f_inliers"] for r in det], 10)
        cls = {"near_planar_only": 0, "low_match_only": 0, "both": 0, "neither": 0}
        for r in und:
            p_, l_ = r["relief"] < rel10, r["n_f_inliers"] < inl10
            cls["both" if p_ and l_ else "near_planar_only" if p_ else "low_match_only" if l_ else "neither"] += 1
        med = lambda xs, k: float(np.median([x[k] for x in xs])) if xs else None
        summ["per_s"].append({"s": s, "n": len(sub), "n_undetected": len(und), "n_stat_nan": sum(1 for r in und if r["t_scene"] is None or not np.isfinite(r["t_scene"])),
                              "relief_p10_detected": float(rel10), "f_inliers_p10_detected": float(inl10), "classes_undetected": cls,
                              "median_detected": {k: med(det, k) for k in ["relief", "depth_range_ratio", "n_matches", "n_f_inliers"]},
                              "median_undetected": {k: med(und, k) for k in ["relief", "depth_range_ratio", "n_matches", "n_f_inliers"]}})
    json.dump({"summary": summ, "rows": res}, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))
