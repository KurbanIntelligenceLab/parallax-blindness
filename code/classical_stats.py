"""Candidate classical evidence statistics on the same matches (advisor decision A, gate selection).

For frames 0 and N-1 of a sequence, exactly as classical_baseline.stat_pair: SIFT (4000 features),
ratio test 0.75, RANSAC homography (1 px) and RANSAC fundamental matrix (1 px, 0.999). On the
F-inliers, e_h = symmetric homography transfer error, e_f = Sampson distance. Candidates:
  t_med     = log((median e_h + 0.05) / (median e_f + 0.05))       (pilot statistic, stat_pair)
  t_p90     = log((p90 e_h + 0.05) / (p90 e_f + 0.05))             (90th percentile instead of median)
  off_plane = fraction of F-inliers with e_h > 1 px                  (share of matches off the dominant plane)
Higher = '3D'. All three are NaN when stat_pair would return NaN (too few features / matches /
inliers, degenerate homography).
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np
import cv2


def stats_pair(a, b, max_feats=4000):
    nan = {"t_med": np.nan, "t_p90": np.nan, "off_plane": np.nan, "n_matches": 0, "n_f_inliers": 0}
    sift = cv2.SIFT_create(nfeatures=max_feats)
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return nan
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    nan["n_matches"] = len(good)
    if len(good) < 20:
        return nan
    pa = np.float32([ka[g.queryIdx].pt for g in good]); pb = np.float32([kb[g.trainIdx].pt for g in good])
    H, mh = cv2.findHomography(pa, pb, cv2.RANSAC, 1.0)
    F, mf = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
    if H is None or F is None or F.shape != (3, 3):
        return nan
    inl = (mf.ravel() > 0)
    pa_i, pb_i = pa[inl], pb[inl]
    nan["n_f_inliers"] = int(inl.sum())
    if len(pa_i) < 10 or abs(np.linalg.det(H)) < 1e-12:
        return nan
    ph = cv2.perspectiveTransform(pa_i[None], H)[0]
    pinv = cv2.perspectiveTransform(pb_i[None], np.linalg.inv(H))[0]
    e_h = 0.5 * (np.linalg.norm(ph - pb_i, axis=1) + np.linalg.norm(pinv - pa_i, axis=1))
    xa = np.c_[pa_i, np.ones(len(pa_i))]; xb = np.c_[pb_i, np.ones(len(pb_i))]
    Fx = xa @ F.T; Ftx = xb @ F
    num = np.sum(xb * Fx, axis=1) ** 2
    den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftx[:, 0] ** 2 + Ftx[:, 1] ** 2
    e_f = np.sqrt(num / np.maximum(den, 1e-12))
    return {"t_med": float(np.log((np.median(e_h) + 0.05) / (np.median(e_f) + 0.05))),
            "t_p90": float(np.log((np.percentile(e_h, 90) + 0.05) / (np.percentile(e_f, 90) + 0.05))),
            "off_plane": float((e_h > 1.0).mean()), "n_matches": len(good), "n_f_inliers": int(inl.sum())}


def seq_stats(sd):
    fr = sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))
    if len(fr) < 2:
        return {"seq_dir": sd, "t_med": None, "t_p90": None, "off_plane": None}
    r = stats_pair(cv2.imread(fr[0]), cv2.imread(fr[-1]))
    return {"seq_dir": sd, **{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", nargs="+", required=True, help="text files of sequence dirs, or twin roots (index_*.jsonl: both members)")
    ap.add_argument("--out", required=True, help="jsonl, one row per sequence")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    seqs = []
    for L in a.list:
        if os.path.isdir(L):
            for f in sorted(glob.glob(os.path.join(L, "index_*.jsonl"))):
                for l in open(f):
                    r = json.loads(l); seqs += [r["scene_dir"], r["print_dir"]]
        else:
            seqs += [l.strip() for l in open(L) if l.strip()]
    with Pool(a.workers) as p:
        res = p.map(seq_stats, seqs, chunksize=8)
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print(len(res), "sequences;", sum(r["t_med"] is None for r in res), "NaN")
