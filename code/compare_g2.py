"""Paired comparison of a fine-tuned checkpoint against base on one F1-type set (G2.a on OOD-real):
difference in P(print reported 3D) (q > 0.5) at a given s, fine-tuned minus base, with a paired bootstrap
over scenes / real sequences (the same resampled groups for both models). Inputs: harness_report.py
reports of both models (they contain f1_<name>_rows). Significant if the 95% CI excludes 0."""
import argparse, json
import numpy as np
from harness_report import scene_of

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--ft", required=True)
    ap.add_argument("--set", required=True, help="f1 set name as in the reports (e.g. oodtum)")
    ap.add_argument("--s", type=float, default=0.08); ap.add_argument("--cls", default="print")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--min_relief", type=float, default=None, help="with --cls scene: skip near-planar items (GT relative relief below it; OOD-real rule 0.02)")
    a = ap.parse_args()
    rb = json.load(open(a.base))[f"f1_{a.set}_rows"]; rf = json.load(open(a.ft))[f"f1_{a.set}_rows"]
    key = next((k for k in next(iter(rb.values())) if abs(float(k) - a.s) < 1e-9), str(a.s))
    items = sorted(i for i in rb if i in rf and key in rb[i] and key in rf[i] and a.cls in rb[i][key] and a.cls in rf[i][key])
    n_np = 0
    if a.cls == "scene" and a.min_relief is not None:
        rel = json.load(open(a.base))[f"f1_{a.set}_relief"]
        keep = [i for i in items if rel[i][key] >= a.min_relief]; n_np = len(items) - len(keep); items = keep
    pb = {i: float(rb[i][key][a.cls] > 0.5) for i in items}; pf = {i: float(rf[i][key][a.cls] > 0.5) for i in items}
    groups = {}
    for i in items:
        groups.setdefault(scene_of(i), []).append(i)
    g = list(groups.values()); rng = np.random.default_rng(0)
    d = lambda its: np.mean([pf[i] for i in its]) - np.mean([pb[i] for i in its])
    bs = [d([i for k in rng.integers(0, len(g), len(g)) for i in g[k]]) for _ in range(a.n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out = {"set": a.set, "s": a.s, "cls": a.cls, "n_items": len(items), "n_near_planar_excluded": n_np, "n_groups": len(g), "p_base": float(np.mean(list(pb.values()))),
           "p_ft": float(np.mean(list(pf.values()))), "diff": float(d(items)), "ci95": [float(lo), float(hi)], "significant": bool(hi < 0 or lo > 0)}
    print(json.dumps(out))
