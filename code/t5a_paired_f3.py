"""Paired comparison of two run conditions on F3 / F3tex (hollow face) for one model (follow-up 21 Oct).

Per hollow trial, t = corr(predicted depth on the face, convex face depth), exactly as harness_report.f3_metrics
(face = GT convex depth > 0 and < 1.5 * dist, at least 50 pixels); t > 0 = convex answer. For each s:
P(hollow reported convex) in both conditions, the paired difference (B - A) with a bootstrap 95% CI over seeds
(the same seeds in both conditions), and the median t. Only seeds present in both conditions enter.
"""
import argparse, json, os
from collections import defaultdict
import numpy as np
from analyze_all import load_out, resize_to
from harness_report import ci


def f3_table(model_dir, list_file):
    tab = defaultdict(dict)
    for sd in [l.strip() for l in open(list_file) if l.strip()]:
        z = load_out(model_dir, sd)
        if z is None:
            continue
        meta = json.load(open(os.path.join(sd, "meta.json")))
        if meta["cls"] != "hollow":
            continue
        gt = np.load(os.path.join(sd.replace("/hollow/", "/convex/"), "gt_depth.npz"))["depth"][0].astype(np.float32)
        pred = z["depth_z"][0]
        gt = resize_to(gt, *pred.shape)
        face = (gt > 0) & (gt < 1.5 * meta["dist"])
        if face.sum() < 50:
            continue
        a_, b_ = pred[face] - pred[face].mean(), gt[face] - gt[face].mean()
        tab[os.path.basename(sd)][meta["s"]] = float((a_ * b_).sum() / np.sqrt((a_ * a_).sum() * (b_ * b_).sum() + 1e-12))
    return tab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="label=out_root:model")
    ap.add_argument("--b", required=True)
    ap.add_argument("--f3", nargs="+", required=True, help="name=list_file")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    (la, pa), (lb, pb) = [x.split("=", 1) for x in (a.a, a.b)]
    da, db = os.path.join(*pa.split(":")), os.path.join(*pb.split(":"))
    rep = {"a": a.a, "b": a.b, "n_boot": a.n_boot}
    for kv in a.f3:
        name, lf = kv.split("=")
        ta, tb = f3_table(da, lf), f3_table(db, lf)
        rows = []
        for s in sorted({s for it in ta for s in ta[it]}):
            items = [it for it in sorted(set(ta) & set(tb)) if s in ta[it] and s in tb[it]]
            xa, xb = np.array([ta[it][s] for it in items]), np.array([tb[it][s] for it in items])
            n = len(items)
            if n == 0:
                continue
            ya, yb = (xa > 0).astype(float), (xb > 0).astype(float)
            idx = [rng.integers(0, n, n) for _ in range(a.n_boot)]
            rows.append({"s": s, "n": n, f"p_convex_{la}": float(ya.mean()), f"p_convex_{la}_ci": ci([ya[i].mean() for i in idx]),
                         f"p_convex_{lb}": float(yb.mean()), f"p_convex_{lb}_ci": ci([yb[i].mean() for i in idx]),
                         "diff_b_minus_a": float(yb.mean() - ya.mean()), "diff_ci": ci([yb[i].mean() - ya[i].mean() for i in idx]),
                         f"t_median_{la}": float(np.median(xa)), f"t_median_{lb}": float(np.median(xb))})
            print(name, json.dumps(rows[-1]), flush=True)
        rep[name] = rows
    json.dump(rep, open(a.report, "w"), indent=1, default=float)
