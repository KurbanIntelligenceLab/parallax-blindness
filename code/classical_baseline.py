"""Classical degeneracy test as a reference observer: homography vs fundamental matrix.

For frame 0 and frame N-1 of a sequence: SIFT matches (ratio test), RANSAC homography and
RANSAC fundamental matrix. Statistic: log ratio of the median symmetric transfer error under the
best homography to the median Sampson error under the best fundamental matrix (+ eps). A flat
print is explained by a homography at every baseline (low value); a 3D scene is not once there is
parallax (high value). This is the textbook planar-degeneracy check (cf. GRIC, Torr 1998),
and it needs no learning. Higher statistic = '3D' answer.
"""
import argparse, glob, json, os
import numpy as np
import cv2


def stat_pair(a, b, max_feats=4000):
    sift = cv2.SIFT_create(nfeatures=max_feats)
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return np.nan, 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 20:
        return np.nan, len(good)
    pa = np.float32([ka[g.queryIdx].pt for g in good]); pb = np.float32([kb[g.trainIdx].pt for g in good])
    H, mh = cv2.findHomography(pa, pb, cv2.RANSAC, 1.0)
    F, mf = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
    if H is None or F is None or F.shape != (3, 3):
        return np.nan, len(good)
    inl = (mf.ravel() > 0)
    pa_i, pb_i = pa[inl], pb[inl]
    if len(pa_i) < 10:
        return np.nan, len(good)
    if abs(np.linalg.det(H)) < 1e-12:                 # degenerate homography (added 21 Oct; pilot outputs unaffected)
        return np.nan, len(good)
    ph = cv2.perspectiveTransform(pa_i[None], H)[0]
    pinv = cv2.perspectiveTransform(pb_i[None], np.linalg.inv(H))[0]
    e_h = 0.5 * (np.linalg.norm(ph - pb_i, axis=1) + np.linalg.norm(pinv - pa_i, axis=1))
    xa = np.c_[pa_i, np.ones(len(pa_i))]; xb = np.c_[pb_i, np.ones(len(pb_i))]
    Fx = xa @ F.T; Ftx = xb @ F
    num = np.sum(xb * Fx, axis=1) ** 2
    den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftx[:, 0] ** 2 + Ftx[:, 1] ** 2
    e_f = np.sqrt(num / np.maximum(den, 1e-12))
    return float(np.log((np.median(e_h) + 0.05) / (np.median(e_f) + 0.05))), len(good)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for sd in [l.strip() for l in open(a.list) if l.strip()]:
        fr = sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))
        if len(fr) < 2:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        t, n = stat_pair(cv2.imread(fr[0]), cv2.imread(fr[-1]))
        rows.append({"seq_dir": sd, "family": meta.get("family"), "cls": meta.get("cls"), "s": meta.get("s", meta.get("s_target")),
                     "mode": meta.get("mode"), "t": t, "n_matches": n})
    json.dump(rows, open(a.out, "w"))
    print(len(rows), "rows")
