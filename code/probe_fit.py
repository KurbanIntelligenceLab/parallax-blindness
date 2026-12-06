"""Linear probes on probe_layers.py features: can a linear read-out tell a flat print from the real scene, per block?

For each block, feature summary and baseline level s: L2 logistic regression (standardised features), C chosen by
an inner grouped CV (LogisticRegressionCV), outer grouped 5-fold CV with scenes as groups (ood_scenes.ood_scene:
recordings of one physical scene never sit on both sides; the two twins of a pair always share a fold). Score =
AUROC of the pooled out-of-fold probabilities (print = positive), 95% CI by a scene-cluster bootstrap of those
scores. Output-level references on the same sequences: mean frame-0 confidence (scene > print) and the frame-0
flatness score of the predicted depth (RMS plane residual / median depth; print flatter), same bootstrap.

Built-in nulls: every block at s = 0 (both twins are the same frames up to independent noise), and the frame-0
summaries of the first frame-attention block (no cross-frame information yet).
"""
import argparse, glob, json, os
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ood_scenes import ood_scene
from probe_hw_check import auroc, flatness


def boot_ci(score, y, groups, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if y[sel].min() != y[sel].max():
            vals.append(auroc(score[sel][y[sel] == 1], score[sel][y[sel] == 0]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def fit_one(X, y, groups, n_outer=5, n_inner=3, Cs=(1e-4, 1e-3, 1e-2, 1e-1)):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_outer).split(X, y, groups):
        inner = list(GroupKFold(n_inner).split(X[tr], y[tr], groups[tr]))
        clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=list(Cs), cv=inner, scoring="roc_auc", max_iter=2000))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_glob", required=True, help="probe_layers shards of ONE model / checkpoint")
    ap.add_argument("--out", required=True, help="json")
    ap.add_argument("--levels", default="0,0.01,0.02,0.04,0.08,0.16,0.32")
    ap.add_argument("--feats", default="f0_patch,f0_tok0,f0_reg,oth_patch")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()

    files = sorted(glob.glob(a.feat_glob))
    ds = [np.load(f) for f in files]
    F = np.concatenate([d["feats"] for d in ds])                                   # [N, B, 4, C] fp16
    cls = np.concatenate([d["cls"] for d in ds]); s = np.concatenate([d["s"] for d in ds])
    src = np.concatenate([d["src_scene"] for d in ds]); seq = np.concatenate([d["seq_dir"] for d in ds])
    depth0 = np.concatenate([d["depth0"] for d in ds]); conf0 = np.concatenate([d["conf0"] for d in ds])
    blocks = list(ds[0]["blocks"]); fnames = list(ds[0]["feat_names"])
    y = (cls == "print").astype(int)
    groups = np.array([ood_scene(str(x)) for x in src])
    Ks = [json.load(open(os.path.join(str(sd), "meta.json")))["K"] for sd in seq]
    flat = np.array([flatness(depth0[i].astype(np.float32), Ks[i], 518) for i in range(len(seq))])
    cmean = conf0.astype(np.float32).reshape(len(seq), -1).mean(1)
    levels = [float(v) for v in a.levels.split(",")]
    feats = [f for f in a.feats.split(",")]
    print(f"[probe_fit] {len(files)} shards, N {len(y)}, blocks {len(blocks)}, scenes {len(np.unique(groups))}, gpu {ds[0]['gpu']}", flush=True)

    out = {"files": files, "gpu": str(ds[0]["gpu"]), "ckpt": str(ds[0]["ckpt"]), "blocks": blocks, "levels": {}}
    for lv in levels:
        sel = np.flatnonzero(np.isclose(s, lv))
        ys, gs = y[sel], groups[sel]
        ref = {"n_print": int(ys.sum()), "n_scene": int((1 - ys).sum()), "n_scenes": int(len(np.unique(gs))),
               "conf_auroc": auroc(-cmean[sel][ys == 1], -cmean[sel][ys == 0]), "conf_ci": boot_ci(-cmean[sel], ys, gs, a.n_boot),
               "flat_auroc": auroc(-flat[sel][ys == 1], -flat[sel][ys == 0]), "flat_ci": boot_ci(-flat[sel], ys, gs, a.n_boot)}
        jobs = [(b, f) for b in range(len(blocks)) for f in feats]
        oofs = Parallel(n_jobs=a.n_jobs)(delayed(fit_one)(F[sel, b, fnames.index(f)].astype(np.float32), ys, gs) for b, f in jobs)
        probes = {}
        for (b, f), oof in zip(jobs, oofs):
            probes.setdefault(f, {})[blocks[b]] = {"auroc": auroc(oof[ys == 1], oof[ys == 0]), "ci": boot_ci(oof, ys, gs, a.n_boot)}
        out["levels"][str(lv)] = {"ref": ref, "probe": probes}
        best = max(((blocks[b], f, probes[f][blocks[b]]["auroc"]) for b, f in jobs), key=lambda t: t[2])
        print(f"  s {lv}: n {len(sel)}  conf {ref['conf_auroc']:.3f}  flat {ref['flat_auroc']:.3f}  best probe {best[0]}/{best[1]} {best[2]:.3f}", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
    print(f"[probe_fit] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
