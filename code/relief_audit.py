"""T7 shortcut audits of the relief-family twins, with breakdowns by s and by lam' family.

The three existing audits are re-used unchanged (imported) and only the bookkeeping is new:
  logistic  shortcut_audit.seq_features (log gain, log Laplacian-variance ratio and colour-histogram distance of frames
            k >= 1 against frame 0) + shortcut_audit.cv_auroc (standardised logistic regression, 5-fold CV grouped by
            object, bootstrap CI over objects). Fitted separately on every subset (all s > 0, each s, each family).
  cnn       probe_cnn.train_model / probe_cnn.evaluate: ResNet-18 single-frame probe (frames k >= 1, frame 0 is identical)
            trained on the train-split objects and scored on the val-split objects (D12 protocol: train volumes -> val).
  noise     noise_audit.seq_score: correlation of the high-pass residuals of frame 0 and frame k on flat pixels whose GT
            correspondence agrees with the fitted homography (score of each sequence; no training).
Label: the lam' twin ('print' dir) = positive. AUROC with a bootstrap 95% CI over objects (groups). --aug / --noise_jpeg
apply the training transform (photo_aug jitter, + fresh noise / JPEG) before measuring, as in the D audits.
Usage: relief_audit.py --audit {logistic,noise,cnn} --root <twin root> --out <json> [--aug --noise_jpeg --workers 32]
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np


def rows_of(root):
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(root, "index_*.jsonl"))) for l in open(f) if l.strip()]


def auc_ci(y, p, g, n=1000, seed=0):
    from sklearn.metrics import roc_auc_score
    if len(set(y)) < 2:
        return None, None
    a = float(roc_auc_score(y, p))
    rng = np.random.default_rng(seed); ug = np.array(sorted(set(g))); idx = {u: np.nonzero(g == u)[0] for u in ug}; bs = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if len(set(y[ii])) == 2:
            bs.append(roc_auc_score(y[ii], p[ii]))
    return a, ([float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None)


def subsets(meta):
    """(name, index array) for all s > 0, each s, each family, each family at s >= 0.08."""
    s = np.array([m["s"] for m in meta]); fam = np.array([m["family"] for m in meta])
    out = [("all", np.arange(len(meta)))]
    out += [(f"s={v}", np.nonzero(s == v)[0]) for v in sorted(set(s))]
    out += [(f"fam={f}", np.nonzero(fam == f)[0]) for f in sorted(set(fam))]
    out += [(f"fam={f},s>=0.08", np.nonzero((fam == f) & (s >= 0.08))[0]) for f in sorted(set(fam))]
    return out


def feat_row(row):
    import shortcut_audit
    try:
        return [{"tag": row["tag"], "group": row["src_scene"], "s": row["s"], "family": row["family"], "cls": c,
                 "x": [float(v) for v in shortcut_audit.seq_features(row[f"{c}_dir"], row["print_dir"])]} for c in ("scene", "print")]
    except Exception as e:
        return [{"tag": row["tag"], "error": str(e)}]


def noise_row(item):
    import noise_audit
    sd, lab, s, g, fam = item
    try:
        return item, noise_audit.seq_score(sd, None)
    except Exception:
        return item, None


def set_aug(a, modules):
    import photo_aug
    photo_aug.NOISE_JPEG = bool(a.noise_jpeg)
    for m in modules:
        m.AUG = bool(a.aug)


def _init_worker(aug, noise_jpeg):
    """Pool initializer: the training-transform flags in every worker (also under the 'spawn' start method)."""
    import photo_aug, shortcut_audit, noise_audit
    photo_aug.NOISE_JPEG = bool(noise_jpeg)
    shortcut_audit.AUG = bool(aug); noise_audit.AUG = bool(aug)


def run_logistic(a, rows):
    import shortcut_audit
    set_aug(a, [shortcut_audit])
    with Pool(a.workers, initializer=_init_worker, initargs=(a.aug, a.noise_jpeg)) as p:
        res = [x for xs in p.map(feat_row, rows, chunksize=4) for x in xs]
    err = [r for r in res if "x" not in r]; res = [r for r in res if "x" in r]
    X = np.array([r["x"] for r in res]); y = np.array([1 if r["cls"] == "print" else 0 for r in res])
    g = np.array([r["group"] for r in res]); nk = X.shape[1] // 3
    cols = {"all": list(range(X.shape[1])), "gain": [3 * k for k in range(nk)], "sharpness": [3 * k + 1 for k in range(nk)],
            "histogram": [3 * k + 2 for k in range(nk)]}
    out = {"n_seq": len(res), "n_errors": len(err), "subsets": {}}
    for name, ii in subsets(res):
        if len(set(g[ii])) < 5 or len(set(y[ii])) < 2:
            continue
        d = {"n_seq": int(len(ii)), "n_groups": int(len(set(g[ii])))}
        for cn, cc in cols.items():
            d[f"auroc_{cn}"], d[f"auroc_{cn}_ci"] = shortcut_audit.cv_auroc(X[ii], y[ii], g[ii], cc)
        out["subsets"][name] = d
    return out


def run_noise(a, rows):
    import noise_audit
    set_aug(a, [noise_audit])
    items = [(r[f"{c}_dir"], int(c == "print"), r["s"], r["src_scene"], r["family"]) for r in rows for c in ("scene", "print")]
    with Pool(a.workers, initializer=_init_worker, initargs=(a.aug, a.noise_jpeg)) as p:
        res = [(x, sc) for x, sc in p.map(noise_row, items, chunksize=4) if sc is not None]
    meta = [{"s": x[2], "family": x[4]} for x, _ in res]
    y = np.array([x[1] for x, _ in res]); sc = np.array([s for _, s in res]); g = np.array([x[3] for x, _ in res])
    out = {"n_seq_scored": len(res), "n_seq": len(items), "subsets": {}}
    for name, ii in subsets(meta):
        a_, ci = auc_ci(y[ii], sc[ii], g[ii])
        if a_ is not None:
            out["subsets"][name] = {"n_seq": int(len(ii)), "auroc": a_, "auroc_ci": ci,
                                    "median_corr_ref": float(np.median(sc[ii][y[ii] == 0])), "median_corr_twin": float(np.median(sc[ii][y[ii] == 1]))}
    return out


def run_cnn(a, rows):
    import random, torch
    import probe_cnn
    set_aug(a, [probe_cnn])
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    fam = {r[f"{c}_dir"]: r["family"] for r in rows for c in ("scene", "print")}
    items = [it for it in probe_cnn.twin_seqs(a.root, lambda v: True)]
    sp = rows_split(rows)
    train = [it for it in items if sp.get(it[0]) == "train"]
    val = [it for it in items if sp.get(it[0]) == "val"]
    model = probe_cnn.train_model(train, a.epochs, a.workers, "cuda")
    p = probe_cnn.evaluate(model, val, "cuda", a.workers, return_scores=True)
    y = np.array([it[1] for it in val]); g = np.array([it[3] for it in val])
    meta = [{"s": it[2], "family": fam[it[0]]} for it in val]
    out = {"gpu": torch.cuda.get_device_name(0), "n_train_seq": len(train), "n_val_seq": len(val), "epochs": a.epochs, "subsets": {}}
    for name, ii in subsets(meta):
        a_, ci = auc_ci(y[ii], p[ii], g[ii])
        if a_ is not None:
            out["subsets"][name] = {"n_seq": int(len(ii)), "n_groups": int(len(set(g[ii]))), "auroc": a_, "auroc_ci": ci}
    with open(a.out.replace(".json", "_scores.jsonl"), "w") as f:
        for it, sc in zip(val, p):
            f.write(json.dumps({"seq": it[0], "label": it[1], "s": it[2], "group": it[3], "family": fam[it[0]], "score": float(sc)}) + "\n")
    return out


_SPLIT = {}


def rows_split(rows):
    if not _SPLIT:
        for r in rows:
            for c in ("scene", "print"):
                _SPLIT[r[f"{c}_dir"]] = r["volume"]
    return _SPLIT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True, choices=["logistic", "noise", "cnn"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--noise_jpeg", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_pairs", type=int, default=0, help="seeded random subset of s > 0 pairs (0 = all)")
    a = ap.parse_args()
    rows = [r for r in rows_of(a.root) if r["s"] > 0]
    if a.max_pairs and len(rows) > a.max_pairs:
        rows = [rows[i] for i in sorted(np.random.default_rng(0).choice(len(rows), a.max_pairs, replace=False))]
    res = {"logistic": run_logistic, "noise": run_noise, "cnn": run_cnn}[a.audit](a, rows)
    res.update(audit=a.audit, root=a.root, n_pairs=len(rows), aug=a.aug, noise_jpeg=a.noise_jpeg)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "subsets"}))
    for k, v in res["subsets"].items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if not kk.endswith("_ci")}))
