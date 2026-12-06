"""Shortcut audit (advisor decision D / D7): can scene and print twins be told apart WITHOUT parallax?

Suspected non-geometric cues: (1) exposure — Hypersim tonemapped previews and real auto-exposure
cameras change brightness across views, while a print (warp of frame 0) keeps frame 0's exposure;
(2) sharpness — the print is a homography resampling of frame 0. Per sequence (each class of each
pair), for frames k = 1..N-1 against frame 0, over the shared valid region (pixels where the print's
GT depth is valid in both frames; the same mask holds for both classes):
  gain_k = median luminance of frame k / median luminance of frame 0   (log)
  lap_k  = Laplacian variance of frame k / Laplacian variance of frame 0 (log)
  hist_k = Bhattacharyya distance of the 8x8x8 colour histograms of frames k and 0
A logistic regression on these 3(N-1) features only (standardised) predicts scene vs print; AUROC by
5-fold cross-validation grouped by source scene (no scene in both train and test folds), per twin
type, with a bootstrap CI over scenes. Per-feature-group AUROCs are reported too.
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np
import cv2


AUG = False


def seq_features(sd, mask_dir):
    fr = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))]
    if AUG:                                                           # audit "after": the training-time jitter (photo_aug.py)
        from photo_aug import jitter_seq_bgr_uint8
        import zlib
        fr = jitter_seq_bgr_uint8(fr, np.random.default_rng(zlib.crc32(sd.encode())))
    m = np.load(os.path.join(mask_dir, "gt_depth.npz"))["depth"] > 0               # print GT validity per frame
    lum = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in fr]
    lap = [cv2.Laplacian(l, cv2.CV_32F) for l in lum]
    feats = []
    for k in range(1, len(fr)):
        v = m[0] & m[k]
        if v.sum() < 1000:
            v = np.ones_like(v)
        g = np.log(max(np.median(lum[k][v]), 1) / max(np.median(lum[0][v]), 1))
        lr = np.log(max(lap[k][v].var(), 1e-6) / max(lap[0][v].var(), 1e-6))
        h0 = cv2.calcHist([fr[0]], [0, 1, 2], v.astype(np.uint8), [8, 8, 8], [0, 256] * 3)
        hk = cv2.calcHist([fr[k]], [0, 1, 2], v.astype(np.uint8), [8, 8, 8], [0, 256] * 3)
        hd = cv2.compareHist(cv2.normalize(h0, None), cv2.normalize(hk, None), cv2.HISTCMP_BHATTACHARYYA)
        feats += [g, lr, hd]
    return feats


def pair_rows(row):
    try:
        return [{"tag": row["tag"], "group": row["src_scene"], "s": row["s"], "cls": c,
                 "x": [float(v) for v in seq_features(row[f"{c}_dir"], row["print_dir"])]}
                for c in ["scene", "print"]]
    except Exception as e:
        return [{"tag": row["tag"], "error": str(e)}]


def cv_auroc(X, y, groups, cols, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(5, len(set(groups)))).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr][:, cols], y[tr])
        p[te] = clf.predict_proba(X[te][:, cols])[:, 1]
    auc = roc_auc_score(y, p)
    rng = np.random.default_rng(seed); ug = np.array(sorted(set(groups))); bs = []
    for _ in range(500):
        pick = rng.choice(ug, len(ug))
        idx = np.concatenate([np.nonzero(groups == g)[0] for g in pick])
        if len(set(y[idx])) == 2:
            bs.append(roc_auc_score(y[idx], p[idx]))
    return float(auc), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True, help="name=twin root (index_*.jsonl)")
    ap.add_argument("--s_min", type=float, default=0.0, help="only pairs with s > s_min (s = 0 pairs are identical)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--noise_jpeg", action="store_true", help="with --aug: also the noise / JPEG re-encode fix")
    ap.add_argument("--aug", action="store_true", help="apply the training photometric jitter before measuring (after-fix audit)")
    a = ap.parse_args()
    AUG = a.aug
    if a.noise_jpeg:
        import photo_aug
        photo_aug.NOISE_JPEG = True
    rep = {}
    for kv in a.roots:
        name, root = kv.split("=")
        rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(root, "index_*.jsonl"))) for l in open(f)]
        if not rows and os.path.exists(os.path.join(root, "list_f1.txt")):          # pilot-generator F1 set
            prs = [l.strip() for l in open(os.path.join(root, "list_f1.txt")) if "/print/" in l]
            rows = [{"tag": os.path.basename(p), "src_scene": "_".join(os.path.basename(p).split("_")[:3]),
                     "s": json.load(open(os.path.join(p, "meta.json")))["s"], "print_dir": p, "scene_dir": p.replace("/print/", "/scene/")} for p in prs]
        rows = [r for r in rows if r["s"] > a.s_min]
        with Pool(a.workers) as p:
            res = [x for xs in p.map(pair_rows, rows, chunksize=4) for x in xs]
        res = [r for r in res if "x" in r]
        X = np.array([r["x"] for r in res]); y = np.array([1 if r["cls"] == "print" else 0 for r in res])
        groups = np.array([r["group"] for r in res])
        nk = X.shape[1] // 3
        out = {"n_pairs": len(rows), "n_seq": len(res), "n_groups": len(set(groups))}
        for fname, cols in [("all", list(range(X.shape[1]))), ("gain", [3 * k for k in range(nk)]),
                            ("sharpness", [3 * k + 1 for k in range(nk)]), ("histogram", [3 * k + 2 for k in range(nk)])]:
            out[f"auroc_{fname}"], out[f"auroc_{fname}_ci"] = cv_auroc(X, y, groups, cols)
        for cls in ["scene", "print"]:
            Z = X[y == (1 if cls == "print" else 0)]
            out[f"median_abs_log_gain_{cls}"] = float(np.median(np.abs(Z[:, [3 * k for k in range(nk)]])))
            out[f"median_log_lap_ratio_{cls}"] = float(np.median(Z[:, [3 * k + 1 for k in range(nk)]]))
        # per evidence level: does the cue track parallax (grows with s) or is it present at the smallest s?
        svals = np.array([r["s"] for r in res])
        out["per_s"] = {}
        for sv in sorted(set(svals)):
            idx = np.nonzero(svals == sv)[0]
            if len(set(groups[idx])) >= 5 and len(set(y[idx])) == 2:
                out["per_s"][str(sv)] = {"n_seq": int(len(idx)),
                                         "auroc_sharpness": cv_auroc(X[idx], y[idx], groups[idx], [3 * k + 1 for k in range(nk)])[0],
                                         "auroc_histogram": cv_auroc(X[idx], y[idx], groups[idx], [3 * k + 2 for k in range(nk)])[0],
                                         "median_log_lap_ratio_scene": float(np.median(X[idx][y[idx] == 0][:, [3 * k + 1 for k in range(nk)]])),
                                         "median_log_lap_ratio_print": float(np.median(X[idx][y[idx] == 1][:, [3 * k + 1 for k in range(nk)]]))}
        rep[name] = out
        print(name, json.dumps(out), flush=True)
        with open(a.out.replace(".json", f"_{name}_rows.jsonl"), "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
    json.dump(rep, open(a.out, "w"), indent=1)
