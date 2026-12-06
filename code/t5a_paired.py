"""Paired comparison of two run conditions on F1 (e.g. images only vs GT cameras given) for one model.

Uses harness_report.f1_table (same relief ratio q and items as the per-model report). For every s and class:
P(reported 3D) = P(q > 0.5) in each condition, the paired difference (condition B - condition A) with a
bootstrap 95% CI over items (items resampled with replacement, the same items in both conditions), and the
median q. Only items present in both conditions enter.
"""
import argparse, json, os
import numpy as np
from harness_report import f1_table, ci

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="label=out_root/model_dir_parent:model, e.g. images=/x/outputs/pilot:mapanything")
    ap.add_argument("--b", required=True)
    ap.add_argument("--f1", nargs="+", required=True, help="name=list_file")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    (la, pa), (lb, pb) = [x.split("=", 1) for x in (a.a, a.b)]
    da = os.path.join(*pa.split(":")); db = os.path.join(*pb.split(":"))
    rep = {"a": a.a, "b": a.b, "n_boot": a.n_boot}
    for kv in a.f1:
        name, lf = kv.split("=")
        ta, tb = f1_table(da, lf), f1_table(db, lf)
        levels = sorted({s for it in ta for s in ta[it]})
        rows = []
        for s in levels:
            for cls in ["print", "scene"]:
                items = [it for it in sorted(set(ta) & set(tb)) if cls in ta[it].get(s, {}) and cls in tb[it].get(s, {})]
                qa = np.array([ta[it][s][cls][0] for it in items]); qb = np.array([tb[it][s][cls][0] for it in items])
                ok = np.isfinite(qa) & np.isfinite(qb); qa, qb = qa[ok], qb[ok]
                n = len(qa)
                if n == 0:
                    continue
                ya, yb = (qa > 0.5).astype(float), (qb > 0.5).astype(float)
                idx = [rng.integers(0, n, n) for _ in range(a.n_boot)]
                rows.append({"s": s, "cls": cls, "n": n,
                             f"p3d_{la}": float(ya.mean()), f"p3d_{la}_ci": ci([ya[i].mean() for i in idx]),
                             f"p3d_{lb}": float(yb.mean()), f"p3d_{lb}_ci": ci([yb[i].mean() for i in idx]),
                             "diff_b_minus_a": float(yb.mean() - ya.mean()), "diff_ci": ci([yb[i].mean() - ya[i].mean() for i in idx]),
                             f"q_median_{la}": float(np.median(qa)), f"q_median_{lb}": float(np.median(qb)),
                             "q_median_diff_ci": ci([np.median(qb[i]) - np.median(qa[i]) for i in idx])})
                print(name, json.dumps(rows[-1]), flush=True)
        rep[name] = rows
    json.dump(rep, open(a.report, "w"), indent=1, default=float)
