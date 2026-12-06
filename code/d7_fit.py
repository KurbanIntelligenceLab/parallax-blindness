"""D7: the A7 / E4 linear probe, trained once on twins, applied unchanged to real windows (exploratory; nothing is tuned on real data).

Probe (A7 / E4, paper Sec. 3.4): VGGT block global23 (last aggregator block), summary f0_patch (frame-0 patch-token mean),
standardised L2 logistic regression with C from a grouped 3-fold CV over Cs 1e-4..1e-1 (scenes as groups, ood_scenes.ood_scene),
i.e. the inner model of probe_fit.fit_one, here fitted once on ALL A7 rows of the training level instead of 5 outer folds:
  p004  OOD v2 processed twins at s = 0.04 (2,380 rows; the paper's 0.97 probe)            -> primary
  pall  the same twins at every s > 0 (0.01 ... 0.32) pooled                                 -> secondary (motion of real windows varies)
Thresholds, fixed on the twin DEV set ooddev (10 TUM recordings, never used to train the probe; processed copy as A7) before any real
window is scored:
  t_rep   98th percentile of the probe score on dev scene twins with GT relief >= 0.02 at s > 0: 2 % of real 3D scenes flagged,
          the frozen rule's own dev scene budget (pooled scene drop <= 0.02); the "use the probe instead of RBA-select" point
  t_trig  5th percentile of the score on dev print twins at s >= 0.04: 95 % of dev prints flagged; the "cheap trigger in front of
          RBA-select" point
A window is flagged as a print when its score is above the threshold. Real-set measures: probe AUROC print vs real (pooled scores,
95 % CI by a cluster bootstrap, probe_fit.boot_ci, 1,000 draws), flagged share at each threshold (TPR on prints, FPR on real 3D),
and RBA-select's flattened share on the same windows (final pipeline = frozen rule + K2; frozen literal next to it), 95 % CIs by
a6_common.boot_ci (2,000 draws, clusters as d7_sets.py).

  python d7_fit.py fit   --a7_glob 'A7/vggt_shard*.npz' --out probes.npz [--a7_fit fit_vggt.json]
  python d7_fit.py check --feat_glob 'D7/d7feats_shard*.npz' --a7_glob ... --base_dirs DIR [DIR ...] --out check.json
  python d7_fit.py eval  --probes probes.npz --feat_glob ... --items items.jsonl --dev_list list_f1_dev.txt --out D7_result
"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a6_common import boot_ci as boot_rate, central_mask, plane_resid, seq_key
from ood_scenes import ood_scene
from probe_fit import boot_ci as boot_auc, fit_one
from probe_hw_check import auroc

BLOCK, FEAT = "global23", "f0_patch"
CS = (1e-4, 1e-3, 1e-2, 1e-1)
Q_REP, Q_TRIG = 0.98, 0.05
MIN_RELIEF = 0.02


def load_a7(a7_glob, block=BLOCK, feat=FEAT):
    X, seq, s, cls, src = [], [], [], [], []
    for f in sorted(glob.glob(a7_glob)):
        d = np.load(f)
        bi, fi = list(d["blocks"]).index(block), list(d["feat_names"]).index(feat)
        X.append(d["feats"][:, bi, fi].astype(np.float32))
        seq.append(d["seq_dir"]); s.append(d["s"]); cls.append(d["cls"]); src.append(d["src_scene"])
    return np.concatenate(X), np.concatenate(seq), np.concatenate(s), np.concatenate(cls), np.concatenate(src)


def fit_full(X, y, groups):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    inner = list(GroupKFold(3).split(X, y, groups))
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=list(CS), cv=inner, scoring="roc_auc", max_iter=2000))
    clf.fit(X, y)
    sc, lr = clf[0], clf[1]
    return {"mean": sc.mean_, "scale": sc.scale_, "coef": lr.coef_[0], "intercept": float(lr.intercept_[0]), "C": float(lr.C_[0])}, clf


def score(p, X):
    """Probe probability of 'print' (same as the sklearn pipeline's predict_proba[:, 1])."""
    z = ((X - p["mean"]) / p["scale"]) @ p["coef"] + p["intercept"]
    return 1.0 / (1.0 + np.exp(-z))


def cmd_fit(a):
    X, seq, s, cls, src = load_a7(a.a7_glob)
    y = (cls == "print").astype(int); g = np.array([ood_scene(str(x)) for x in src])
    out, info = {}, {}
    for name, sel in [("p004", np.isclose(s, 0.04)), ("pall", s > 0.005)]:
        idx = np.flatnonzero(sel)
        p, clf = fit_full(X[idx], y[idx], g[idx])
        assert np.allclose(score(p, X[idx]), clf.predict_proba(X[idx])[:, 1], atol=1e-6), "score() differs from the sklearn pipeline"
        for k, v in p.items():
            out[f"{name}_{k}"] = v
        info[name] = {"n": int(len(idx)), "n_print": int(y[idx].sum()), "n_scenes": int(len(np.unique(g[idx]))), "C": p["C"],
                      "levels": sorted({round(float(v), 4) for v in s[idx]})}
        print(f"[d7 fit] {name}: n {len(idx)}, C {p['C']}", flush=True)
    # reproduction of the A7 / E4 number with the same features and folds (probe_fit.fit_one, A7 row order)
    idx = np.flatnonzero(np.isclose(s, 0.04))
    oof = fit_one(X[idx], y[idx], g[idx])
    info["a7_repro_oof_auroc_s004"] = auroc(oof[y[idx] == 1], oof[y[idx] == 0])
    if a.a7_fit:
        info["a7_saved_auroc_s004"] = json.load(open(a.a7_fit))["levels"]["0.04"]["probe"][FEAT][BLOCK]["auroc"]
    print(f"[d7 fit] A7 OOF AUROC s=0.04 {BLOCK}/{FEAT}: {info['a7_repro_oof_auroc_s004']:.4f} (saved {info.get('a7_saved_auroc_s004')})", flush=True)
    np.savez(a.out, **out, info=json.dumps(info), block=BLOCK, feat=FEAT, a7_glob=a.a7_glob)
    json.dump(info, open(a.out.replace(".npz", "_info.json"), "w"), indent=1)


def load_feats(feat_glob):
    F, seq, nf, D = [], [], [], []
    for f in sorted(glob.glob(feat_glob)):
        d = np.load(f)
        bi, fi = list(d["blocks"]).index(BLOCK), list(d["feat_names"]).index(FEAT)
        F.append(d["feats"][:, bi, fi].astype(np.float32)); seq.append(d["seq_dir"]); nf.append(d["n_frames"]); D.append(d["depth0"])
        gpu = str(d["gpu"])
    return np.concatenate(F), np.array([str(x) for x in np.concatenate(seq)]), np.concatenate(nf), np.concatenate(D), gpu


def cmd_check(a):
    """(1) d7_feats vs the saved A7 features of the same twin windows (all 4 summaries of global23);
    (2) d7_feats frame-0 depth vs run_models.py base outputs of the same windows (area-resized to 74 x 74)."""
    import cv2
    res, new = {}, {}
    for f in sorted(glob.glob(a.feat_glob)):
        d = np.load(f)
        bi = list(d["blocks"]).index(BLOCK)
        new.update({str(sd): (d["feats"][i, bi].astype(np.float32), d["depth0"][i].astype(np.float32)) for i, sd in enumerate(d["seq_dir"])})
    a7 = {}
    for f in sorted(glob.glob(a.a7_glob)):
        z = np.load(f)
        want = [i for i, sd in enumerate(z["seq_dir"]) if str(sd) in new]
        if want:
            bi = list(z["blocks"]).index(BLOCK)
            for i in want:
                a7[str(z["seq_dir"][i])] = (z["feats"][i, bi].astype(np.float32), z["depth0"][i].astype(np.float32))
    diffs = [float(np.max(np.abs(new[k][0] - v[0]))) for k, v in a7.items()]
    ddiff = [float(np.max(np.abs(new[k][1] - v[1]))) for k, v in a7.items()]
    res["a7_rows"] = len(a7); res["a7_feat_maxabs"] = max(diffs) if diffs else None; res["a7_depth0_maxabs"] = max(ddiff) if ddiff else None
    rows = []
    for k, (_, d0) in new.items():
        for bd in a.base_dirs:
            fb = os.path.join(bd, seq_key(k) + ".npz")
            if os.path.exists(fb):
                zb = np.load(fb)["depth_z"][0].astype(np.float32)
                ref = cv2.resize(zb, (74, 74), interpolation=cv2.INTER_AREA).astype(np.float16).astype(np.float32)
                rows.append({"sd": k, "base": bd, "maxabs": float(np.max(np.abs(ref - d0))),
                             "rel_med": float(np.median(np.abs(ref - d0) / np.maximum(np.abs(ref), 1e-6)))})
    res["base_rows"] = rows
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def dev_table(seq, sc_p):
    rows = []
    for i, sd in enumerate(seq):
        m = json.load(open(os.path.join(sd, "meta.json")))
        r_gt = float("nan")
        if m["cls"] == "scene":
            z = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float64)
            msk = central_mask(*z.shape) & (z > 0)
            if msk.sum() >= 100:
                r_gt = plane_resid(np.where(z > 0, 1.0 / np.maximum(z, 1e-9), 0), msk)
        rows.append({"sd": sd, "label": int(m["cls"] == "print"), "s": float(m["s"]), "cluster": ood_scene(m["src_scene"]),
                     "r_gt": r_gt, **{k: float(v[i]) for k, v in sc_p.items()}})
    return rows


def rate(rows, key, thr):
    v = np.array([r[key] > thr for r in rows], float)
    return {"n": int(len(v)), "rate": float(v.mean()) if len(v) else float("nan"),
            "ci": boot_rate(v, [r["cluster"] for r in rows]) if len(v) else [float("nan")] * 2}


def flat_rate(rows, key="k2_switch"):
    v = np.array([bool(r[key]) for r in rows], float)
    return {"n": int(len(v)), "rate": float(v.mean()) if len(v) else float("nan"),
            "ci": boot_rate(v, [r["cluster"] for r in rows]) if len(v) else [float("nan")] * 2}


def auc(pos, neg, key):
    if not pos or not neg:
        return None
    sp, sn = np.array([r[key] for r in pos]), np.array([r[key] for r in neg])
    sc = np.concatenate([sp, sn]); y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    g = np.array([f"p|{r['cluster']}" for r in pos] + [f"n|{r['cluster']}" for r in neg]) if pos[0]["set"] != neg[0]["set"] else \
        np.array([r["cluster"] for r in pos] + [r["cluster"] for r in neg])
    return {"auroc": auroc(sp, sn), "ci": boot_auc(sc, y, g), "n_pos": len(sp), "n_neg": len(sn),
            "clusters": int(len(np.unique(g)))}


def cmd_eval(a):
    P = dict(np.load(a.probes, allow_pickle=True))
    probes = {nm: {k: P[f"{nm}_{k}"] for k in ("mean", "scale", "coef", "intercept")} for nm in ("p004", "pall")}
    F, seq, nf, _, gpu = load_feats(a.feat_glob)
    pos_of = {sd: i for i, sd in enumerate(seq)}
    sc = {nm: score(p, F) for nm, p in probes.items()}
    # ---- dev thresholds (before any real window is looked at)
    dev_seq = [l.strip() for l in open(a.dev_list) if l.strip()]
    miss = [sd for sd in dev_seq if sd not in pos_of]
    assert not miss, f"{len(miss)} dev windows without features"
    di = np.array([pos_of[sd] for sd in dev_seq])
    dev = dev_table(dev_seq, {nm: v[di] for nm, v in sc.items()})
    for r in dev:
        r["set"] = "dev"
    thr = {}
    for nm in probes:
        sce = np.array([r[nm] for r in dev if r["label"] == 0 and r["s"] > 0.005 and r["r_gt"] >= MIN_RELIEF])
        prn = np.array([r[nm] for r in dev if r["label"] == 1 and r["s"] >= 0.035])
        thr[nm] = {"t_rep": float(np.quantile(sce, Q_REP)), "t_trig": float(np.quantile(prn, Q_TRIG)), "n_dev_scene": int(len(sce)),
                   "n_dev_print": int(len(prn))}
    res = {"gpu": gpu, "block": BLOCK, "feat": FEAT, "probe_info": json.loads(str(P["info"])), "thresholds": thr, "dev": {}, "sets": {}}
    # dev reference rows
    for nm in probes:
        out = {}
        for lv in sorted({round(r["s"], 4) for r in dev}):
            pr = [r for r in dev if round(r["s"], 4) == lv and r["label"] == 1]
            se = [r for r in dev if round(r["s"], 4) == lv and r["label"] == 0 and r["r_gt"] >= MIN_RELIEF]
            out[str(lv)] = {"auc": auc(pr, se, nm), "tpr_rep": rate(pr, nm, thr[nm]["t_rep"]), "fpr_rep": rate(se, nm, thr[nm]["t_rep"]),
                            "tpr_trig": rate(pr, nm, thr[nm]["t_trig"]), "fpr_trig": rate(se, nm, thr[nm]["t_trig"])}
        pr = [r for r in dev if r["s"] >= 0.035 and r["label"] == 1]; se = [r for r in dev if r["s"] >= 0.035 and r["label"] == 0 and r["r_gt"] >= MIN_RELIEF]
        out["s>=0.04"] = {"auc": auc(pr, se, nm), "tpr_rep": rate(pr, nm, thr[nm]["t_rep"]), "fpr_rep": rate(se, nm, thr[nm]["t_rep"]),
                          "tpr_trig": rate(pr, nm, thr[nm]["t_trig"]), "fpr_trig": rate(se, nm, thr[nm]["t_trig"])}
        res["dev"][nm] = out
    # ---- real windows
    items = [json.loads(l) for l in open(a.items)]
    miss = [it["sd"] for it in items if it["sd"] not in pos_of]
    res["missing_features"] = len(miss)
    items = [it for it in items if it["sd"] in pos_of]
    for it in items:
        i = pos_of[it["sd"]]
        it["n_frames"] = int(nf[i])
        for nm in probes:
            it[nm] = float(sc[nm][i])
    groups = {
        "phone_all": lambda r: r["set"] == "phone",
        "phone_sweep": lambda r: r["set"] == "phone" and r["sub"] == "sweep",
        "3dvi_stereo": lambda r: r["set"] == "3dvi_stereo",
        "3dvi_multi": lambda r: r["set"] == "3dvi_multi",
        "pt_main": lambda r: r["set"] == "pt" and r["sub"] != "screen_moving",
        "pt_moving_screen": lambda r: r["set"] == "pt" and r["sub"] == "screen_moving",
        "oulu_print": lambda r: r["set"] == "oulu" and r["sub"] in ("print", "real"),
        "oulu_replay": lambda r: r["set"] == "oulu" and r["sub"] in ("replay", "real"),
        "ark": lambda r: r["set"] == "ark",
    }
    ark = [r for r in items if r["set"] == "ark"]
    for gname, f in groups.items():
        for sname, sf in [("all", lambda r: True), ("s>=0.04", lambda r: r.get("s") is not None and np.isfinite(r["s"]) and r["s"] >= 0.035)]:
            R = [r for r in items if f(r) and sf(r)]
            if not R:
                continue
            pos = [r for r in R if r["label"] == 1]; neg = [r for r in R if r["label"] == 0]
            rec = {"n_pos": len(pos), "n_neg": len(neg), "clusters": len({r["cluster"] for r in R})}
            for nm in probes:
                rec[nm] = {"auc_within": auc(pos, neg, nm),
                           "auc_vs_ark": auc(pos, [r for r in ark if sf(r)], nm) if pos and not neg else None,
                           "score_median_pos": float(np.median([r[nm] for r in pos])) if pos else None,
                           "score_median_neg": float(np.median([r[nm] for r in neg])) if neg else None,
                           "flag_rep_pos": rate(pos, nm, thr[nm]["t_rep"]) if pos else None,
                           "flag_rep_neg": rate(neg, nm, thr[nm]["t_rep"]) if neg else None,
                           "flag_trig_pos": rate(pos, nm, thr[nm]["t_trig"]) if pos else None,
                           "flag_trig_neg": rate(neg, nm, thr[nm]["t_trig"]) if neg else None}
            rec["rba_pos"] = flat_rate(pos) if pos else None
            rec["rba_neg"] = flat_rate(neg) if neg else None
            rec["rba_frozen_pos"] = flat_rate(pos, "frozen_switch") if pos else None
            rec["rba_frozen_neg"] = flat_rate(neg, "frozen_switch") if neg else None
            rec["rba_missing"] = sum(r["k2_outcome"] == "missing" for r in R)
            # agreement of the probe at t_rep with RBA-select on positives (both flag / only probe / only RBA)
            if pos:
                pf = np.array([r["p004"] > thr["p004"]["t_rep"] for r in pos]); rf = np.array([r["k2_switch"] for r in pos])
                rec["p004_vs_rba_pos"] = {"both": int((pf & rf).sum()), "probe_only": int((pf & ~rf).sum()),
                                          "rba_only": int((~pf & rf).sum()), "neither": int((~pf & ~rf).sum())}
            res["sets"][f"{gname}|{sname}"] = rec
    # pooled: every real print (phone screens, 3DVI, PlanarTrack main, OULU prints) vs every real 3D window (phone rooms, ARKit, OULU real)
    P_ = [r for r in items if r["label"] == 1 and not (r["set"] == "pt" and r["sub"] == "screen_moving") and not (r["set"] == "oulu" and r["sub"] == "replay")]
    N_ = [r for r in items if r["label"] == 0]
    for r in P_ + N_:
        r["cluster_pooled"] = f"{r['set']}|{r['cluster']}"
    big = lambda r: r.get("s") is not None and np.isfinite(r["s"]) and r["s"] >= 0.035
    for sname, sf in [("all", lambda r: True), ("s>=0.04", big)]:
        Pp = [dict(r, cluster=r["cluster_pooled"]) for r in P_ if sf(r)]
        Nn = [dict(r, cluster=r["cluster_pooled"]) for r in N_ if sf(r)]
        res["sets"][f"pooled|{sname}"] = {nm: {"auc_within": auc(Pp, Nn, nm)} for nm in probes}
        res["sets"][f"pooled|{sname}"].update({"n_pos": len(Pp), "n_neg": len(Nn)})
    # pre-specified reading (LOG [D7][PRE-SPEC]), primary probe p004
    pa = res["sets"]["pooled|s>=0.04"]["p004"]["auc_within"]
    fprs = {k: res["sets"][f"{k}|all"]["p004"]["flag_rep_neg"] for k in ("ark", "oulu_print", "phone_all")}
    big_fpr = [v["rate"] for k, v in fprs.items() if v and v["n"] >= 30]
    if pa["ci"][1] < 0.70 or any(x > 0.10 for x in big_fpr):
        verdict = "does not transfer"
    elif pa["ci"][0] >= 0.80 and all(x <= 0.05 for x in big_fpr):
        verdict = "transfers"
    else:
        verdict = "partial"
    res["reading"] = {"pooled_s004_auroc": pa, "fpr_t_rep": fprs, "verdict": verdict}
    json.dump(res, open(a.out + ".json", "w"), indent=1, default=float)
    with open(a.out + "_rows.jsonl", "w") as fo:
        for r in dev + items:
            fo.write(json.dumps({k: v for k, v in r.items() if k not in ("rba_file",)}, default=float) + "\n")
    print(f"[d7 eval] thresholds {json.dumps(thr)}; missing features {res['missing_features']}; wrote {a.out}.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit"); f.add_argument("--a7_glob", required=True); f.add_argument("--out", required=True); f.add_argument("--a7_fit")
    c = sp.add_parser("check"); c.add_argument("--feat_glob", required=True); c.add_argument("--a7_glob", required=True)
    c.add_argument("--base_dirs", nargs="+", default=[]); c.add_argument("--out", required=True)
    e = sp.add_parser("eval"); e.add_argument("--probes", required=True); e.add_argument("--feat_glob", required=True)
    e.add_argument("--items", required=True); e.add_argument("--dev_list", required=True); e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fit": cmd_fit, "check": cmd_check, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
