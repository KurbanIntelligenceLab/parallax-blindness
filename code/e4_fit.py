"""E4 probe controls: the A7 linear probe on control features, with A7's probe and splits.

The probe is probe_fit.fit_one and the CI probe_fit.boot_ci, imported unchanged (standardised L2 logistic regression,
C from an inner grouped 3-fold CV over Cs 1e-4..1e-1; outer grouped 5-fold CV with physical scenes as groups,
ood_scenes.ood_scene; pooled out-of-fold AUROC, print = positive; 95% CI by a 1,000-draw scene bootstrap, seed 0).
Rows are put in the order of the A7 shards (--align_glob, matched by seq_dir) so the folds are A7's folds.

Two inputs:
  --feat_glob     probe_layers.py shards of a control network (random-init VGGT): one probe per block x summary
                  (no output references: the heads are random too).
  --baseline_npz  e4_baselines.py features: one probe per set (cls_sift, pix_diff, pix_rf). cls_sift NaNs (pairs
                  where stats_pair fails) are replaced by the column median of that s level and flagged by one
                  missing-indicator column per pair (label-free). Reference: AUROC of the single harness statistic
                  off_plane on pair (0, S-1) (and t_med), no probe, NaN -> level median.
"""
import argparse, glob, json
import numpy as np
from joblib import Parallel, delayed

from ood_scenes import ood_scene
from probe_fit import boot_ci, fit_one
from probe_hw_check import auroc


def align(seq, align_glob):
    """Indices that put rows in A7 shard order (rows absent from A7 -> error)."""
    ref = np.concatenate([np.load(f)["seq_dir"] for f in sorted(glob.glob(align_glob))])
    pos = {str(x): i for i, x in enumerate(ref)}
    miss = [str(x) for x in seq if str(x) not in pos]
    assert not miss, f"{len(miss)} rows not in the A7 shards, e.g. {miss[:2]}"
    return np.argsort([pos[str(x)] for x in seq], kind="stable")


def impute_sift(X):
    X = X.copy()
    miss = np.stack([np.isnan(X[:, 5 * k:5 * k + 3]).any(1) for k in range(X.shape[1] // 5)], 1).astype(np.float64)
    med = np.nanmedian(X, 0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isnan(X), med[None], X)
    return np.concatenate([X, miss], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_glob", default=None)
    ap.add_argument("--baseline_npz", default=None)
    ap.add_argument("--align_glob", default=None, help="A7 shards (e.g. full/vggt_shard*.npz) whose row order is used")
    ap.add_argument("--out", required=True, help="json")
    ap.add_argument("--levels", default="0,0.01,0.02,0.04,0.08,0.16,0.32")
    ap.add_argument("--feats", default="f0_patch,f0_tok0,f0_reg,oth_patch", help="probe_layers summaries")
    ap.add_argument("--blocks", default="", help="comma list of block names (default: all)")
    ap.add_argument("--sets", default="cls_sift,pix_diff,pix_rf", help="baseline feature sets")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    assert (a.feat_glob is None) != (a.baseline_npz is None), "give exactly one of --feat_glob / --baseline_npz"

    if a.feat_glob:
        files = sorted(glob.glob(a.feat_glob))
        ds = [np.load(f) for f in files]
        blocks_all = list(ds[0]["blocks"]); fnames = list(ds[0]["feat_names"])
        blocks = a.blocks.split(",") if a.blocks else blocks_all
        bi = [blocks_all.index(b) for b in blocks]
        feats = a.feats.split(",")
        F = np.concatenate([d["feats"][:, bi] for d in ds])                       # [N, len(blocks), 4, C] fp16
        cat = lambda k: np.concatenate([d[k] for d in ds])
        seq, cls, s, src = cat("seq_dir"), cat("cls"), cat("s"), cat("src_scene")
        info = {"files": files, "gpu": str(ds[0]["gpu"]), "ckpt": str(ds[0]["ckpt"]), "blocks": blocks}
    else:
        d = np.load(a.baseline_npz)
        seq, cls, s, src = d["seq_dir"], d["cls"], d["s"], d["src_scene"]
        sets = {k: d[k].astype(np.float64) for k in a.sets.split(",")}
        info = {"files": [a.baseline_npz], "rf_seed": int(d["rf_seed"]), "sets": list(sets)}
    o = align(seq, a.align_glob) if a.align_glob else np.arange(len(seq))
    seq, cls, s, src = seq[o], cls[o], s[o], src[o]
    if a.feat_glob:
        F = F[o]
    else:
        sets = {k: v[o] for k, v in sets.items()}
    y = (cls == "print").astype(int)
    groups = np.array([ood_scene(str(x)) for x in src])
    print(f"[e4_fit] N {len(y)}, scenes {len(np.unique(groups))}, aligned {bool(a.align_glob)}, {info.get('ckpt', info.get('sets'))}", flush=True)

    out = {**info, "levels": {}}
    for lv in [float(v) for v in a.levels.split(",")]:
        sel = np.flatnonzero(np.isclose(s, lv))
        if not len(sel):
            continue
        ys, gs = y[sel], groups[sel]
        rec = {"n_print": int(ys.sum()), "n_scene": int((1 - ys).sum()), "n_scenes": int(len(np.unique(gs)))}
        if a.feat_glob:
            Fs = F[sel]
            jobs = [(b, f) for b in range(len(blocks)) for f in feats]
            oofs = Parallel(n_jobs=a.n_jobs)(delayed(fit_one)(Fs[:, b, fnames.index(f)].astype(np.float32), ys, gs) for b, f in jobs)
            probes = {}
            for (b, f), oof in zip(jobs, oofs):
                probes.setdefault(f, {})[blocks[b]] = {"auroc": auroc(oof[ys == 1], oof[ys == 0]), "ci": boot_ci(oof, ys, gs, a.n_boot)}
            best = max(((blocks[b], f, probes[f][blocks[b]]["auroc"]) for b, f in jobs), key=lambda t: t[2])
            msg = f"best {best[0]}/{best[1]} {best[2]:.3f}"
        else:
            Xs = {k: (impute_sift(v[sel]) if k == "cls_sift" else v[sel]) for k, v in sets.items()}
            oofs = Parallel(n_jobs=min(len(Xs), 8) if a.n_jobs < 0 else a.n_jobs)(delayed(fit_one)(X.astype(np.float32), ys, gs) for X in Xs.values())
            probes = {k: {"auroc": auroc(oof[ys == 1], oof[ys == 0]), "ci": boot_ci(oof, ys, gs, a.n_boot)} for k, oof in zip(Xs, oofs)}
            if "cls_sift" in sets:
                raw = sets["cls_sift"][sel]
                ref = {}
                for name, col in [("off_plane_k3", 12), ("t_med_k3", 10)]:            # pair (0, S-1); higher = 3D = scene
                    x = raw[:, col].copy(); nan = np.isnan(x); x[nan] = np.nanmedian(x)
                    ref[name] = {"auroc": auroc(-x[ys == 1], -x[ys == 0]), "ci": boot_ci(-x, ys, gs, a.n_boot), "n_nan": int(nan.sum())}
                rec["ref"] = ref
            msg = "  ".join(f"{k} {v['auroc']:.3f}" for k, v in probes.items())
        rec["probe"] = probes
        out["levels"][str(lv)] = rec
        print(f"  s {lv}: n {len(sel)} ({rec['n_scenes']} scenes)  {msg}", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
    print(f"[e4_fit] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
