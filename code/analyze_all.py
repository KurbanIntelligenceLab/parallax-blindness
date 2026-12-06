"""Feasibility analysis for F1 (print vs scene), F3 (hollow vs convex face) and real TUM data.

F1: t = relief ratio q = plane-residual of predicted inverse depth / plane-residual of the 3D
    scene's ground-truth inverse depth (same reference view, central 80% of the image).
    q ~ 1: 3D answer; q ~ 0: flat answer. Class 'scene' (3D) vs 'print' (flat).
F3: t = corr(predicted depth on face pixels, convex face depth); > 0 = convex answer.
TUM: t = absolute relative plane residual of predicted inverse depth (scale-free);
    classes 'structure' (3D) vs 'nostructure' (flat poster).
For each evidence level: AUC, d' (criterion-free), fraction of prior-favoured answers on the
incongruent class (print reported as 3D: q > 0.5; hollow reported convex: t > 0), and the mean
confidence on the analysed region (higher = more confident for every model here).
"""
import argparse, glob, json, os
import numpy as np
from score import auc, dprime_from_auc, bootstrap_dprime, threshold_at


def plane_resid(inv, mask):
    h, w = inv.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.c_[xx[mask], yy[mask], np.ones(mask.sum())]
    d = inv[mask] / np.mean(inv[mask])
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    return float(np.std(d - A @ coef))


def central_mask(h, w, frac=0.8):
    m = np.zeros((h, w), bool)
    y0, x0 = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    m[y0:h - y0, x0:w - x0] = True
    return m


def resize_to(a, h, w):
    import cv2
    return cv2.resize(np.asarray(a, np.float32), (w, h), interpolation=cv2.INTER_NEAREST)


def load_out(model_dir, seq_dir):
    key = seq_dir.rstrip("/").replace("/", "__")[-180:]
    f = os.path.join(model_dir, key + ".npz")
    return np.load(f, allow_pickle=True) if os.path.exists(f) else None


def conf2d(z):
    c = z["conf"][0]
    return c[..., 0] if c.ndim == 3 else c


def f1_rows(model_dir, list_file):
    rows = []
    for sd in [l.strip() for l in open(list_file) if l.strip()]:
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        scene_sd = sd.replace("/print/", "/scene/")
        gt = np.load(os.path.join(scene_sd, "gt_depth.npz"))["depth"][0].astype(np.float32)
        pred = z["depth_z"][0]
        h, w = pred.shape
        gt = resize_to(gt, h, w)
        m = central_mask(h, w) & (gt > 0) & (pred > 0)
        q = plane_resid(1 / pred, m) / max(plane_resid(1 / gt, m), 1e-9)
        rows.append({"s": meta["s"], "cls": meta["cls"], "t": q, "conf": float(np.mean(conf2d(z)[m])),
                     "dprime_ske": meta.get("dprime_ske")})
    return rows


def f3_rows(model_dir, list_file):
    rows = []
    for sd in [l.strip() for l in open(list_file) if l.strip()]:
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        convex_sd = sd.replace("/hollow/", "/convex/")
        gt = np.load(os.path.join(convex_sd, "gt_depth.npz"))["depth"][0].astype(np.float32)
        pred = z["depth_z"][0]
        h, w = pred.shape
        gt = resize_to(gt, h, w)
        face = (gt > 0) & (gt < 1.5 * meta["dist"])
        if face.sum() < 50:
            continue
        a, b = pred[face] - pred[face].mean(), gt[face] - gt[face].mean()
        t = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
        rows.append({"s": meta["s"], "cls": meta["cls"], "t": t, "conf": float(np.mean(conf2d(z)[face]))})
    return rows


def tum_rows(model_dir, list_file):
    rows = []
    for sd in [l.strip() for l in open(list_file) if l.strip()]:
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        pred = z["depth_z"][0]
        h, w = pred.shape
        gt = resize_to(np.load(os.path.join(sd, "gt_depth_ref.npz"))["depth"].astype(np.float32), h, w)
        m = central_mask(h, w) & (gt > 0) & (pred > 0)
        rows.append({"s": meta["s_target"], "s_ach": float(np.mean(meta["s_achieved"])),
                     "cls": "print" if meta["flat"] else "scene", "seq": meta["seq"],
                     "t": plane_resid(1 / pred, m), "t_gt": plane_resid(1 / gt, m),
                     "conf": float(np.mean(conf2d(z)[m]))})
    return rows


def illusion_rows(model_dir, list_file):
    rows = []
    for sd in [l.strip() for l in open(list_file) if l.strip()]:
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        g = np.load(os.path.join(sd, "gt.npz"))
        pred = z["depth_z"][0]
        h, w = pred.shape
        mask = resize_to(g["mask"].astype(np.float32), h, w) > 0.5
        disp = resize_to(g["disp"], h, w)
        m = mask & (pred > 0) & (disp > 0)
        if m.sum() < 100:
            continue
        rows.append({"scene": meta["scene"], "mode": meta["mode"], "category": meta["category"],
                     "t": plane_resid(1 / pred, m), "t_gt": plane_resid(disp, m),
                     "conf": float(np.mean(conf2d(z)[m])),
                     "s": (meta["median_disp_px"] or 0) / 1543.5 if meta["mode"] == "stereo" else 0.0})
    return rows


def yes_no(k_hit, n_hit, k_fa, n_fa):
    """Yes/no sensitivity and criterion for the decision 'prior-favoured answer' (log-linear correction)."""
    from scipy.stats import norm
    H = (k_hit + 0.5) / (n_hit + 1); F = (k_fa + 0.5) / (n_fa + 1)
    return float(norm.ppf(H) - norm.ppf(F)), float(-0.5 * (norm.ppf(H) + norm.ppf(F)))


def crossover(svals, pvals):
    """Evidence level where P(prior answer | incongruent class) first drops below 0.5 (log-s interp)."""
    sv = [x for x in svals]; pv = list(pvals)
    for i in range(1, len(sv)):
        if pv[i - 1] >= 0.5 > pv[i]:
            a, b = (np.log(sv[i - 1]) if sv[i - 1] > 0 else np.log(sv[i]) - 1.0), np.log(sv[i])
            return float(np.exp(a + (pv[i - 1] - 0.5) * (b - a) / (pv[i - 1] - pv[i])))
    return float("nan") if pv and pv[-1] >= 0.5 else (float(sv[0]) if pv and pv[0] < 0.5 else float("nan"))


def curves(rows, pos_cls, neg_cls, prior_rule):
    out = []
    for s in sorted({r["s"] for r in rows}):
        pos = [r["t"] for r in rows if r["s"] == s and r["cls"] == pos_cls]
        neg = [r["t"] for r in rows if r["s"] == s and r["cls"] == neg_cls]
        if len(pos) < 2 or len(neg) < 2:
            continue
        A = auc(pos, neg)
        pos = [x for x in pos if x == x]; neg = [x for x in neg if x == x]
        A = auc(pos, neg)
        kh = sum(prior_rule(x) for x in pos); kf = sum(prior_rule(x) for x in neg)
        dyn, crit = yes_no(kh, len(pos), kf, len(neg))
        out.append({"s": s, "n_pos": len(pos), "n_neg": len(neg), "auc": A,
                    "dprime_yesno": dyn, "criterion": crit, "p_prior_on_congruent": kh / len(pos),
                    "dprime": dprime_from_auc(A, len(pos), len(neg)),
                    "ci95": bootstrap_dprime(pos, neg, 500).tolist(),
                    "p_prior_on_incongruent": float(np.mean([prior_rule(x) for x in neg])),
                    "t_pos_median": float(np.median(pos)), "t_neg_median": float(np.median(neg)),
                    "conf_pos": float(np.mean([r["conf"] for r in rows if r["s"] == s and r["cls"] == pos_cls])),
                    "conf_neg": float(np.mean([r["conf"] for r in rows if r["s"] == s and r["cls"] == neg_cls]))})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["f1", "f3", "tum", "illusion"])
    ap.add_argument("--list", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    rep = {}
    for m in a.models:
        md = os.path.join(a.out_root, m)
        if a.family == "f1":
            rows = f1_rows(md, a.list); c = curves(rows, "scene", "print", lambda q: q > 0.5)
        elif a.family == "f3":
            rows = f3_rows(md, a.list); c = curves(rows, "convex", "hollow", lambda t: t > 0)
        elif a.family == "illusion":
            rows = illusion_rows(md, a.list)
            from scipy.stats import wilcoxon
            mono = {r["scene"]: r for r in rows if r["mode"] == "mono"}; st = {r["scene"]: r for r in rows if r["mode"] == "stereo"}
            both = sorted(set(mono) & set(st))
            tm = np.array([mono[k]["t"] for k in both]); ts = np.array([st[k]["t"] for k in both]); tg = np.array([st[k]["t_gt"] for k in both])
            rep[m] = {"n_pairs": len(both), "relief_mono_median": float(np.median(tm)), "relief_stereo_median": float(np.median(ts)),
                      "relief_gt_median": float(np.median(tg)), "frac_stereo_flatter": float(np.mean(ts < tm)),
                      "wilcoxon_p": float(wilcoxon(tm, ts).pvalue) if len(both) > 5 else None,
                      "s_stereo_median": float(np.median([st[k]["s"] for k in both])),
                      "conf_mono": float(np.mean([mono[k]["conf"] for k in both])), "conf_stereo": float(np.mean([st[k]["conf"] for k in both]))}
            print(m, json.dumps(rep[m], default=float), flush=True)
            continue
        else:
            rows = tum_rows(md, a.list); c = curves(rows, "scene", "print", lambda t: False)
        rep[m] = {"n_rows": len(rows), "curve": c,
                  "crossover_s": crossover([x["s"] for x in c], [x["p_prior_on_incongruent"] for x in c]),
                  "threshold_s_dprime1": threshold_at([x["s"] for x in c if x["s"] > 0], [x["dprime"] for x in c if x["s"] > 0])}
        if a.family == "tum":
            rep[m]["gt_relief"] = {cl: float(np.median([r["t_gt"] for r in rows if r["cls"] == cl])) for cl in ["scene", "print"]}
            rep[m]["pred_relief_by_s"] = {f"{s}": {cl: float(np.median([r["t"] for r in rows if r["s"] == s and r["cls"] == cl]))
                                                    for cl in ["scene", "print"]} for s in sorted({r["s"] for r in rows})}
        print(m, json.dumps(rep[m], default=float)[:1500], flush=True)
    json.dump(rep, open(a.report, "w"), indent=1, default=float)
